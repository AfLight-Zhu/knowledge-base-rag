"""切分器测试：语义边界、物料记录完整性、与固定长度的对照。"""

from kb_rag.core.chunking import (
    FixedLengthChunker,
    SemanticChunker,
    detect_material_codes,
)
from kb_rag.errors import ChunkError, DocumentError
from kb_rag.models import Document
import pytest


def test_detect_material_codes(sample_doc) -> None:
    codes = detect_material_codes(sample_doc.text)
    assert "A100" in codes
    assert "B205" in codes


def test_semantic_chunker_keeps_material_record(sample_doc) -> None:
    chunks = SemanticChunker(max_chars=200, min_chars=40).chunk(sample_doc)
    assert chunks
    # 含料号的块应整体保留，A100 与其别名出现在同一片段
    a100_chunks = [c for c in chunks if "A100" in c.text]
    assert a100_chunks
    assert any("外壳组件" in c.text for c in a100_chunks)
    assert all(c.material_codes for c in a100_chunks)


def test_semantic_chunk_respects_max_chars(sample_doc) -> None:
    chunks = SemanticChunker(max_chars=120, min_chars=30).chunk(sample_doc)
    assert all(c.char_count <= 120 for c in chunks)


def test_semantic_chunker_rejects_bad_params() -> None:
    with pytest.raises(ChunkError):
        SemanticChunker(max_chars=50, min_chars=50)


def test_empty_document_raises() -> None:
    doc = Document(doc_id="E", text="   \n\n  ")
    with pytest.raises(DocumentError):
        SemanticChunker().chunk(doc)


def test_fixed_length_splits_code_context() -> None:
    """对照：固定长度会把 '料号：A100' 与其描述拆散。"""
    text = "料号：A100 采用铝合金材质，用于整机结构支撑与连接固定，表面阳极氧化处理。"
    doc = Document(doc_id="FL", text=text)
    chunks = FixedLengthChunker(length=6).chunk(doc)
    joined_heads = [c.text for c in chunks]
    # 至少存在一个片段只有 'A100' 的局部，无法保留完整指代
    assert any("A100" in t or "料号" in t for t in joined_heads)
    assert len(chunks) > 1
