"""生成后端（可插拔、可 mock）。

- ``LLMProvider``：抽象接口；
- ``MockLLM``：确定性"引用式"生成器，测试与离线演示用；
- ``OpenAILLM``：OpenAI 兼容聊天适配器，仅 production 使用，测试不调用。
"""

from __future__ import annotations

import json
import urllib.request
from abc import ABC, abstractmethod

from ..errors import GenerationError
from ..models import Citation, ScoredChunk


class LLMProvider(ABC):
    """生成接口。"""

    @abstractmethod
    def answer(
        self,
        question: str,
        evidence: list[ScoredChunk],
        *,
        temperature: float = 0.0,
    ) -> str:
        """根据证据生成答案正文（答案中应含 [n] 引用标记）。"""


class MockLLM(LLMProvider):
    """确定性生成器：把证据摘录拼成带 [n] 引用的答案，无需网络。"""

    def answer(
        self,
        question: str,
        evidence: list[ScoredChunk],
        *,
        temperature: float = 0.0,
    ) -> str:
        if not evidence:
            return "知识库中未检索到与问题相关的内容，建议补充相关文档后再试。"
        lines = [f"根据知识库资料，针对“{question}”检索到以下要点："]
        for idx, item in enumerate(evidence, start=1):
            snippet = item.chunk.text.replace("\n", " ").strip()
            if len(snippet) > 120:
                snippet = snippet[:120] + "…"
            material = ",".join(item.chunk.material_codes)
            tail = f"（关联料号：{material}）" if material else ""
            lines.append(f"[{idx}] {snippet}{tail}")
        lines.append("以上信息来自引用来源，请以原始文档为准。")
        return "\n".join(lines)


class OpenAILLM(LLMProvider):
    """OpenAI 兼容聊天适配器（真实服务）。"""

    def __init__(self, model: str, api_key: str, base_url: str) -> None:
        if not api_key:
            raise GenerationError("OpenAILLM 缺少 api_key")
        self.model = model
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")

    def answer(
        self,
        question: str,
        evidence: list[ScoredChunk],
        *,
        temperature: float = 0.0,
    ) -> str:  # pragma: no cover - 需网络
        context = "\n\n".join(
            f"[{i}] 来源={c.chunk.source} 章节={c.chunk.section}\n{c.chunk.text}"
            for i, c in enumerate(evidence, start=1)
        )
        system = (
            "你是企业知识库问答助手。只依据提供的证据回答，"
            "每个要点后用 [n] 标注引用编号；证据不足时明确说明。"
        )
        payload = json.dumps(
            {
                "model": self.model,
                "temperature": temperature,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": f"问题：{question}\n\n证据：\n{context}"},
                ],
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=payload,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            return body["choices"][0]["message"]["content"].strip()
        except Exception as exc:
            raise GenerationError("LLM API 调用失败", detail=str(exc)) from exc


def build_citations(evidence: list[ScoredChunk]) -> list[Citation]:
    """把证据片段转换为引用溯源条目。"""
    citations: list[Citation] = []
    for idx, item in enumerate(evidence, start=1):
        chunk = item.chunk
        quote = chunk.text.replace("\n", " ").strip()
        if len(quote) > 100:
            quote = quote[:100] + "…"
        citations.append(
            Citation(
                index=idx,
                chunk_id=chunk.chunk_id,
                doc_id=chunk.doc_id,
                source=chunk.source,
                section=chunk.section,
                material_codes=chunk.material_codes,
                quote=quote,
            )
        )
    return citations


def build_llm(provider: str, *, model: str, api_key: str, base_url: str) -> LLMProvider:
    """工厂：按配置构造生成后端。"""
    if provider == "mock":
        return MockLLM()
    if provider == "openai":
        return OpenAILLM(model, api_key, base_url)
    raise GenerationError(f"未知 LLM provider: {provider}")
