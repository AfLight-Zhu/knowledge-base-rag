"""端到端 RAG 链路测试（离线）。"""

import pytest

from kb_rag.api.app import KnowledgeBaseApp
from kb_rag.errors import DocumentError


def test_ingest_stats(service, sample_doc) -> None:
    stats = service.ingest([sample_doc])
    assert stats.document_count == 1
    assert stats.chunk_count > 0
    assert stats.material_link_count > 0
    assert "示例数据" in stats.demo_note


def test_ask_returns_citations(service, sample_doc) -> None:
    service.ingest([sample_doc])
    ans = service.ask("A100 铝壳的材质是什么？")
    assert ans.answer
    assert ans.citations
    assert all(c.chunk_id and c.source for c in ans.citations)
    assert ans.retrieved_chunk_ids


def test_ask_material_hits_canonical(service, sample_doc) -> None:
    service.ingest([sample_doc])
    ans = service.ask("密封胶 B205 耐温多少")
    # 别名 SEAL-88 / 高温胶 应归一到 MAT-B205
    assert "MAT-B205" in ans.material_hits


def test_app_facade(service, sample_doc) -> None:
    app = KnowledgeBaseApp(service)
    app.build([sample_doc])
    ans = app.query("A100 用于什么")
    payload = app.answer_to_dict(ans)
    assert payload["question"] == "A100 用于什么"
    assert isinstance(payload["citations"], list)


def test_empty_question_rejected(service, sample_doc) -> None:
    service.ingest([sample_doc])
    with pytest.raises(DocumentError):
        service.ask("   ")


def test_empty_documents_rejected(service) -> None:
    with pytest.raises(DocumentError):
        service.ingest([])


def test_ask_before_ingest(service) -> None:
    ans = service.ask("任意问题")
    assert "未检索到" in ans.answer
    assert ans.citations == []
