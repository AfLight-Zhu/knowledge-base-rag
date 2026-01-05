"""轻量应用控制器：面向脚本/上层框架的统一入口。

不依赖任何 Web 框架，保持核心可测试；上层可用 FastAPI 直接包装本控制器。
"""

from __future__ import annotations

from ..models import Answer, Document, IngestStats
from ..services.rag_service import RAGService


class KnowledgeBaseApp:
    """应用门面。"""

    def __init__(self, service: RAGService | None = None) -> None:
        self.service = service or RAGService()

    def build(self, documents: list[Document]) -> IngestStats:
        """建库入口。"""
        return self.service.ingest(documents)

    def query(self, question: str) -> Answer:
        """问答入口。"""
        return self.service.ask(question)

    def answer_to_dict(self, answer: Answer) -> dict:
        """转换为可序列化字典（供 HTTP/CLI 输出）。"""
        return answer.model_dump(mode="json")
