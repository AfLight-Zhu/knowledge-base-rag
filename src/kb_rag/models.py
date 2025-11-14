"""领域数据模型（pydantic），贯穿整条 RAG 链路。"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, field_validator


class Document(BaseModel):
    """原始输入文档。"""

    doc_id: str = Field(min_length=1, description="文档唯一标识")
    title: str = Field(default="", description="文档标题")
    text: str = Field(min_length=1, description="文档正文")
    source: str = Field(default="", description="来源路径/系统，用于溯源")
    metadata: dict[str, Any] = Field(default_factory=dict)


class Chunk(BaseModel):
    """语义切分后的知识片段，携带物料关联线索与溯源信息。"""

    chunk_id: str
    doc_id: str
    text: str = Field(min_length=1)
    source: str = ""
    section: str = ""
    material_codes: list[str] = Field(default_factory=list)
    aliases: list[str] = Field(default_factory=list)
    canonical_ids: list[str] = Field(default_factory=list)
    char_count: int = 0

    @field_validator("char_count", mode="before")
    @classmethod
    def _default_char_count(cls, v: int, info) -> int:  # noqa: ANN001
        # 兼容未显式传入时由 text 推导
        if v in (None, 0):
            text = (info.data or {}).get("text", "")
            return len(text) if isinstance(text, str) else 0
        return v


class ScoredChunk(BaseModel):
    """带相似度分数的检索候选。"""

    chunk: Chunk
    score: float
    stage: str = "retrieval"  # retrieval / rerank


class Citation(BaseModel):
    """引用溯源条目。"""

    index: int
    chunk_id: str
    doc_id: str
    source: str
    section: str = ""
    material_codes: list[str] = Field(default_factory=list)
    quote: str = Field(default="", description="被引用的原文摘录")


class Answer(BaseModel):
    """RAG 最终答案。"""

    question: str
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    material_hits: list[str] = Field(default_factory=list)
    retrieved_chunk_ids: list[str] = Field(default_factory=list)


class IngestStats(BaseModel):
    """建库统计。"""

    document_count: int = 0
    chunk_count: int = 0
    material_link_count: int = 0
    demo_note: str = "示例数据：统计值来自本地演示文档，非真实生产指标"
