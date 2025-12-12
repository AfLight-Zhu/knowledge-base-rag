"""向量化后端（可插拔、可 mock）。

- ``EmbeddingProvider``：抽象接口；
- ``HashingEmbedding``：纯 Python 确定性本地向量，离线可用（特征哈希 + 中英文 n-gram）；
- ``OpenAIEmbedding``：真实服务适配器，仅在 production 且配置密钥时使用，测试中不调用；
- ``MockEmbedding``：测试用固定向量。

说明：HashingEmbedding 是"离线可演示"的确定性近似，不是语义嵌入模型；
真实项目可在不改调用方的情况下替换为 OpenAI/bge 等模型。
"""

from __future__ import annotations

import hashlib
import math
import re
from abc import ABC, abstractmethod

from ..errors import EmbeddingError
from ..models import Chunk

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+|[\u4e00-\u9fff]")


class EmbeddingProvider(ABC):
    """向量化接口。"""

    @property
    @abstractmethod
    def dimension(self) -> int:
        """向量维度。"""

    @abstractmethod
    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """把一批文本编码为向量列表。"""

    def embed_chunks(self, chunks: list[Chunk]) -> list[list[float]]:
        """便捷方法：切分片段 -> 拼接料号线索后编码。"""
        return self.embed_texts([_enrich(c) for c in chunks])


def _enrich(chunk: Chunk) -> str:
    """把物料线索拼入片段文本，强化料号召回（料号重复一次加权）。"""
    hints = " ".join(dict.fromkeys(chunk.material_codes + chunk.aliases + chunk.canonical_ids))
    return f"{chunk.section}\n{chunk.text}\n[物料线索] {hints}".strip()


def _tokenize(text: str) -> list[str]:
    """中英文分词 + 中文 bigram，兼顾中文无空格特性。"""
    tokens = _TOKEN_RE.findall(text.lower())
    bigrams = [a + b for a, b in zip(tokens, tokens[1:]) if re.match(r"[\u4e00-\u9fff]", a)]
    return tokens + bigrams


class HashingEmbedding(EmbeddingProvider):
    """确定性特征哈希向量（无需模型、无需网络）。

    使用 double hashing 减少冲突，输出 L2 归一化向量，可直接做余弦相似度。
    """

    def __init__(self, dimension: int = 256) -> None:
        if dimension <= 0:
            raise EmbeddingError("dimension 必须为正")
        self._dim = dimension

    @property
    def dimension(self) -> int:
        return self._dim

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not isinstance(texts, list):
            raise EmbeddingError("embed_texts 需要 list[str]")
        return [self._embed_one(t) for t in texts]

    def _embed_one(self, text: str) -> list[float]:
        if not isinstance(text, str):
            raise EmbeddingError("待编码文本必须为 str")
        vec = [0.0] * self._dim
        tokens = _tokenize(text)
        if not tokens:
            # 空文本给一个稳定的非零向量，避免后续除零
            vec[0] = 1.0
            return vec
        for token in tokens:
            h1 = int.from_bytes(hashlib.md5(token.encode("utf-8")).digest()[:8], "big")
            h2 = int.from_bytes(hashlib.sha1(token.encode("utf-8")).digest()[:8], "big")
            idx = h1 % self._dim
            sign = 1.0 if h2 % 2 == 0 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]


class MockEmbedding(EmbeddingProvider):
    """测试用：把 token 集合映射为固定独热式向量，完全可预测。"""

    def __init__(self, dimension: int = 64) -> None:
        self._dim = dimension

    @property
    def dimension(self) -> int:
        return self._dim

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        result: list[list[float]] = []
        for text in texts:
            vec = [0.0] * self._dim
            for token in _tokenize(text):
                vec[int(hashlib.md5(token.encode()).hexdigest(), 16) % self._dim] += 1.0
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            result.append([v / norm for v in vec])
        return result


class OpenAIEmbedding(EmbeddingProvider):
    """OpenAI 兼容 embeddings 适配器（真实服务）。

    仅在 production 模式构造；测试通过 mock 替换，不会发起网络请求。
    """

    def __init__(self, model: str, api_key: str, base_url: str, dimension: int) -> None:
        if not api_key:
            raise EmbeddingError("OpenAIEmbedding 缺少 api_key")
        self.model = model
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self._dim = dimension

    @property
    def dimension(self) -> int:
        return self._dim

    def embed_texts(self, texts: list[str]) -> list[list[float]]:  # pragma: no cover - 需网络
        import json
        import urllib.request

        payload = json.dumps({"model": self.model, "input": texts}).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/embeddings",
            data=payload,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            vectors = [item["embedding"] for item in body["data"]]
        except Exception as exc:
            raise EmbeddingError("Embedding API 调用失败", detail=str(exc)) from exc
        if len(vectors) != len(texts):
            raise EmbeddingError("Embedding API 返回数量不匹配")
        return vectors


def build_embedding(provider: str, *, dimension: int, model: str, api_key: str, base_url: str) -> EmbeddingProvider:
    """工厂：按配置构造向量后端。"""
    if provider == "local":
        return HashingEmbedding(dimension)
    if provider == "mock":
        return MockEmbedding(dimension)
    if provider == "openai":
        return OpenAIEmbedding(model, api_key, base_url, dimension)
    raise EmbeddingError(f"未知 embedding provider: {provider}")
