"""向量库（可插拔、可 mock）。

- ``VectorStore``：抽象接口；
- ``InMemoryVectorStore``：纯 Python 余弦相似度实现，供演示与测试；
- ``FaissVectorStore``：可选适配器，仅在环境安装 faiss-cpu 时启用。

生产可替换为 Milvus / FAISS / 云向量库，调用方无需改动。
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass

from ..errors import VectorStoreError
from ..models import Chunk, ScoredChunk


@dataclass
class _Record:
    chunk: Chunk
    vector: list[float]


class VectorStore(ABC):
    """向量检索接口。"""

    @abstractmethod
    def add(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        """写入片段与向量。"""

    @abstractmethod
    def search(self, query_vector: list[float], top_k: int) -> list[ScoredChunk]:
        """返回相似度最高的 top_k 片段。"""

    @abstractmethod
    def __len__(self) -> int:
        """库内片段数量。"""

    def clear(self) -> None:  # pragma: no cover - 默认空实现
        """清空（可选实现）。"""


def cosine(a: list[float], b: list[float]) -> float:
    """计算余弦相似度，含维度与零向量边界校验。"""
    if len(a) != len(b):
        raise VectorStoreError("向量维度不一致", detail=f"{len(a)} vs {len(b)}")
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


class InMemoryVectorStore(VectorStore):
    """内存向量库：线性扫描 + 余弦相似度，适合中小规模与离线演示。"""

    def __init__(self) -> None:
        self._records: list[_Record] = []

    def add(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        if len(chunks) != len(vectors):
            raise VectorStoreError("chunks 与 vectors 数量不一致")
        for chunk, vector in zip(chunks, vectors):
            if not vector:
                raise VectorStoreError("向量不能为空", detail=chunk.chunk_id)
            self._records.append(_Record(chunk=chunk, vector=list(vector)))

    def search(self, query_vector: list[float], top_k: int) -> list[ScoredChunk]:
        if top_k <= 0:
            raise VectorStoreError("top_k 必须为正")
        if not self._records:
            return []
        scored = [
            ScoredChunk(chunk=r.chunk, score=cosine(query_vector, r.vector), stage="retrieval")
            for r in self._records
        ]
        scored.sort(key=lambda s: s.score, reverse=True)
        return scored[:top_k]

    def __len__(self) -> int:
        return len(self._records)

    def clear(self) -> None:
        self._records.clear()


class FaissVectorStore(VectorStore):
    """FAISS 适配器（可选依赖 faiss-cpu）。

    未在环境安装 faiss 时，构造即抛错，调用方可降级到 InMemoryVectorStore。
    """

    def __init__(self, dimension: int) -> None:
        try:
            import faiss  # type: ignore
        except ImportError as exc:  # pragma: no cover - 取决于环境
            raise VectorStoreError("未安装 faiss-cpu，请 pip install faiss-cpu 或改用 local") from exc
        self._faiss = faiss
        self._index = faiss.IndexFlatIP(dimension)
        self._chunks: list[Chunk] = []

    def add(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        import numpy as np  # type: ignore

        if len(chunks) != len(vectors):
            raise VectorStoreError("chunks 与 vectors 数量不一致")
        if not vectors:
            return
        matrix = np.asarray(vectors, dtype="float32")
        self._index.add(matrix)
        self._chunks.extend(chunks)

    def search(self, query_vector: list[float], top_k: int) -> list[ScoredChunk]:  # pragma: no cover
        import numpy as np  # type: ignore

        if not self._chunks:
            return []
        query = np.asarray([query_vector], dtype="float32")
        scores, indices = self._index.search(query, min(top_k, len(self._chunks)))
        return [
            ScoredChunk(chunk=self._chunks[int(i)], score=float(s), stage="retrieval")
            for s, i in zip(scores[0], indices[0])
            if i != -1
        ]

    def __len__(self) -> int:
        return len(self._chunks)


def build_vector_store(kind: str, *, dimension: int) -> VectorStore:
    """工厂：按配置构造向量库。"""
    if kind == "memory":
        return InMemoryVectorStore()
    if kind == "faiss":
        return FaissVectorStore(dimension)
    raise VectorStoreError(f"未知 vector store: {kind}")
