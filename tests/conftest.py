"""公共 pytest fixture：把 src 加入路径并提供可复用的领域对象。"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from kb_rag.config import Settings  # noqa: E402
from kb_rag.core.embedding import HashingEmbedding, MockEmbedding  # noqa: E402
from kb_rag.core.llm import MockLLM  # noqa: E402
from kb_rag.core.reranker import HeuristicReranker  # noqa: E402
from kb_rag.core.vectorstore import InMemoryVectorStore  # noqa: E402
from kb_rag.models import Document  # noqa: E402
from kb_rag.services.material_dictionary import (  # noqa: E402
    MaterialDictionary,
    MaterialEntry,
    build_default_dictionary,
)
from kb_rag.services.rag_service import RAGService  # noqa: E402

SAMPLE_TEXT = (
    "# 铝合金外壳物料说明\n"
    "外壳组件（料号：A100，图号 AL-6101）采用 6061 铝合金压铸成型，"
    "表面做阳极氧化处理，用于整机结构支撑。\n\n"
    "## 耐高温密封胶\n"
    "高温胶 SEAL-88（料号 B205）耐温 200 摄氏度，用于外壳接缝处的密封，"
    "固化时间为 24 小时。\n\n"
    "## 装配注意事项\n"
    "装配时先涂抹密封胶，再合上铝壳，静置 24 小时后进入质检环节。"
)


@pytest.fixture()
def settings() -> Settings:
    """demo 模式配置，无需任何密钥。"""
    return Settings(mode="demo", chunk_max_chars=200, chunk_min_chars=40)


@pytest.fixture()
def sample_doc() -> Document:
    """演示文档（示例数据）。"""
    return Document(
        doc_id="DOC-001",
        title="外壳与密封件物料手册",
        text=SAMPLE_TEXT,
        source="examples://material_handbook.md",
    )


@pytest.fixture()
def materials() -> MaterialDictionary:
    return build_default_dictionary()


@pytest.fixture()
def service(settings, materials) -> RAGService:
    """完全离线的 RAG 服务：本地向量 + 内存库 + 启发式精排 + Mock LLM。"""
    return RAGService(
        settings=settings,
        embedding=HashingEmbedding(settings.embedding_dim),
        store=InMemoryVectorStore(),
        reranker=HeuristicReranker(),
        llm=MockLLM(),
        materials=materials,
    )


@pytest.fixture()
def custom_materials() -> MaterialDictionary:
    return MaterialDictionary(
        [MaterialEntry(canonical_id="X-1", name="轴承", codes={"6201"}, aliases={"深沟球轴承"})]
    )


__all__ = [
    "MockEmbedding",
    "SAMPLE_TEXT",
    "custom_materials",
    "materials",
    "sample_doc",
    "service",
    "settings",
]
