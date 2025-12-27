"""RAG 编排服务：把切分 -> 向量化 -> 检索 -> 重排序 -> 生成串成一条链路。"""

from __future__ import annotations

from ..config import Settings, get_settings
from ..core.chunking import SemanticChunker
from ..core.embedding import EmbeddingProvider, build_embedding
from ..core.llm import LLMProvider, build_citations, build_llm
from ..core.reranker import HeuristicReranker, Reranker
from ..core.vectorstore import VectorStore, build_vector_store
from ..errors import DocumentError, KBRAGError
from ..models import Answer, Document, IngestStats
from .material_dictionary import MaterialDictionary


class RAGService:
    """企业知识库 RAG 服务。

    所有外部依赖（embedding / vector store / llm / reranker / 物料词典）
    均通过构造参数注入，便于 mock 与替换实现。
    """

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        embedding: EmbeddingProvider | None = None,
        store: VectorStore | None = None,
        reranker: Reranker | None = None,
        llm: LLMProvider | None = None,
        materials: MaterialDictionary | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.materials = materials or MaterialDictionary()
        self.chunker = SemanticChunker(
            max_chars=self.settings.chunk_max_chars,
            min_chars=self.settings.chunk_min_chars,
        )
        self.embedding = embedding or build_embedding(
            self.settings.embedding_provider,
            dimension=self.settings.embedding_dim,
            model=self.settings.embedding_model,
            api_key=self.settings.llm_api_key,
            base_url=self.settings.llm_base_url,
        )
        self.store = store or build_vector_store("memory", dimension=self.settings.embedding_dim)
        self.reranker = reranker or HeuristicReranker()
        self.llm = llm or build_llm(
            self.settings.llm_provider,
            model=self.settings.llm_model,
            api_key=self.settings.llm_api_key,
            base_url=self.settings.llm_base_url,
        )
        self._ingest_stats = IngestStats()

    @property
    def last_ingest_stats(self) -> IngestStats:
        """最近一次建库的统计信息。"""
        return self._ingest_stats

    def ingest(self, documents: list[Document]) -> IngestStats:
        """建库：切分 -> 物料关联 -> 向量化 -> 写入。"""
        if not documents:
            raise DocumentError("文档列表为空")
        chunks = self.chunker.chunk_many(documents)
        link_count = 0
        for chunk in chunks:
            canonical = self.materials.match_text(chunk.text)
            chunk.canonical_ids = canonical
            # 把命中的字面键（编码/别名）附加到片段，增强检索线索
            for cid in canonical:
                try:
                    entry = self.materials.lookup(cid)
                except KBRAGError:
                    continue
                for code in sorted(entry.codes):
                    if code.lower() in chunk.text.lower() and code not in chunk.aliases:
                        chunk.aliases.append(code)
                link_count += 1
        vectors = self.embedding.embed_chunks(chunks)
        self.store.add(chunks, vectors)
        self._ingest_stats = IngestStats(
            document_count=len(documents),
            chunk_count=len(chunks),
            material_link_count=link_count,
        )
        return self._ingest_stats

    def ask(self, question: str, *, top_k: int | None = None) -> Answer:
        """问答：检索 -> 精排 -> 生成 -> 组装引用溯源。"""
        if not isinstance(question, str) or not question.strip():
            raise DocumentError("问题不能为空")
        k = top_k or self.settings.retrieval_top_k
        q_vector = self.embedding.embed_texts([question])[0]
        candidates = self.store.search(q_vector, self.settings.rerank_candidate_n)
        ranked = self.reranker.rerank(question, candidates)[:k]
        answer_text = self.llm.answer(question, ranked, temperature=self.settings.llm_temperature)
        citations = build_citations(ranked)
        material_hits: list[str] = []
        for item in ranked:
            for cid in item.chunk.canonical_ids:
                if cid not in material_hits:
                    material_hits.append(cid)
        return Answer(
            question=question,
            answer=answer_text,
            citations=citations,
            material_hits=material_hits,
            retrieved_chunk_ids=[i.chunk.chunk_id for i in ranked],
        )
