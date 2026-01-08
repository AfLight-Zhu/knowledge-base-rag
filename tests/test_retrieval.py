"""向量、向量库与重排序测试（全部离线）。"""

import pytest

from kb_rag.core.embedding import HashingEmbedding, MockEmbedding, OpenAIEmbedding
from kb_rag.core.llm import MockLLM
from kb_rag.core.reranker import HeuristicReranker, IdentityReranker
from kb_rag.core.vectorstore import InMemoryVectorStore, cosine
from kb_rag.errors import EmbeddingError, VectorStoreError
from kb_rag.models import Chunk, ScoredChunk


def _chunk(cid: str, text: str, codes=None) -> Chunk:
    return Chunk(chunk_id=cid, doc_id="D", text=text, material_codes=codes or [], char_count=len(text))


def test_hashing_embedding_dimension_and_norm() -> None:
    emb = HashingEmbedding(64)
    vec = emb.embed_texts(["铝合金外壳 A100"])[0]
    assert len(vec) == 64
    assert abs(sum(v * v for v in vec) - 1.0) < 1e-6


def test_embedding_deterministic() -> None:
    emb = HashingEmbedding(64)
    assert emb.embed_texts(["密封胶 B205"]) == emb.embed_texts(["密封胶 B205"])


def test_empty_text_embedding_is_safe() -> None:
    vec = HashingEmbedding(32).embed_texts([""])[0]
    assert len(vec) == 32 and any(v != 0 for v in vec)


def test_embedding_rejects_non_string() -> None:  # pragma: no cover - 边界
    with pytest.raises(EmbeddingError):
        HashingEmbedding(8).embed_texts([123])  # type: ignore[list-item]


def test_openai_embedding_requires_key() -> None:
    with pytest.raises(EmbeddingError):
        OpenAIEmbedding("m", "", "http://x", 8)


def test_cosine_dimension_mismatch() -> None:
    with pytest.raises(VectorStoreError):
        cosine([1.0, 0.0], [1.0])


def test_vectorstore_search_and_clear() -> None:
    emb = MockEmbedding(32)
    store = InMemoryVectorStore()
    chunks = [_chunk("c1", "铝壳 A100", ["A100"]), _chunk("c2", "密封胶 B205", ["B205"])]
    store.add(chunks, emb.embed_chunks(chunks))
    assert len(store) == 2
    res = store.search(emb.embed_texts(["A100 铝壳"])[0], 1)
    assert len(res) == 1 and res[0].chunk.chunk_id == "c1"
    store.clear()
    assert len(store) == 0


def test_vectorstore_add_mismatch() -> None:
    with pytest.raises(VectorStoreError):
        InMemoryVectorStore().add([_chunk("c", "x")], [])


def test_reranker_code_hit_boost() -> None:
    cands = [
        ScoredChunk(chunk=_chunk("c1", "普通描述", ["A100"]), score=0.5),
        ScoredChunk(chunk=_chunk("c2", "密封胶", ["B205"]), score=0.6),
    ]
    ranked = HeuristicReranker().rerank("A100 的规格", cands)
    assert ranked[0].chunk.chunk_id == "c1"  # 料号精确命中，即使向量分略低


def test_identity_reranker_keeps_order() -> None:
    cands = [ScoredChunk(chunk=_chunk("c1", "a"), score=0.9), ScoredChunk(chunk=_chunk("c2", "b"), score=0.1)]
    out = IdentityReranker().rerank("q", cands)
    assert [c.chunk.chunk_id for c in out] == ["c1", "c2"]


def test_mock_llm_cites_evidence() -> None:
    evidence = [ScoredChunk(chunk=_chunk("c1", "A100 为铝合金外壳", ["A100"]), score=0.9)]
    text = MockLLM().answer("A100 是什么", evidence)
    assert "[1]" in text and "A100" in text
