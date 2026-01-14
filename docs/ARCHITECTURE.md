# 架构设计

## 1. 分层

本项目采用「接口层 → 服务层 → 核心算法层」的分层，所有外部依赖可注入、可 mock。

```mermaid
flowchart TD
    A["接口层 api/app.py<br/>KnowledgeBaseApp"] --> B["服务层 services/rag_service.py<br/>RAGService 编排"]
    B --> C["物料词典 services/material_dictionary.py"]
    B --> D["核心层 core/"]
    D --> D1["chunking 语义切分"]
    D --> D2["embedding 向量化"]
    D --> D3["vectorstore 检索"]
    D --> D4["reranker 重排序"]
    D --> D5["llm 生成 + 引用"]
    B --> E["config.py / errors.py / models.py"]
```

- **接口层**：无 Web 框架依赖的门面，便于 FastAPI/CLI 直接包装。
- **服务层**：编排完整链路，负责物料关联与统计。
- **核心层**：每类算法都有抽象基类 + 至少一个离线实现 + 一个真实服务适配器（如 OpenAI/FAISS）。
- **横切**：集中配置（fail fast）、类型化异常、pydantic 数据模型。

## 2. 数据流

```mermaid
sequenceDiagram
    participant U as 用户
    participant App as KnowledgeBaseApp
    participant S as RAGService
    participant Ch as Chunker
    participant MD as 物料词典
    participant Em as Embedding
    participant VS as VectorStore
    participant RR as Reranker
    participant LLM as LLM

    Note over U,LLM: 建库阶段
    U->>App: build(documents)
    App->>S: ingest()
    S->>Ch: 语义切分（标题/段落/物料记录）
    Ch-->>S: Chunks（携带料号）
    S->>MD: match_text() 归一 canonical_id
    S->>Em: embed_chunks()
    S->>VS: add(chunks, vectors)

    Note over U,LLM: 问答阶段
    U->>App: query(question)
    App->>S: ask()
    S->>Em: embed_texts(question)
    S->>VS: search(top_n)
    VS-->>S: 初检候选
    S->>RR: rerank(question, candidates)
    RR-->>S: 精排候选
    S->>LLM: answer(question, evidence)
    LLM-->>S: 带 [n] 引用的答案
    S-->>App: Answer(citations, material_hits)
```

## 3. 关键设计决策

1. **语义切分而非固定长度**：按标题/空行分段，含料号的「物料记录」整体保留，超长块按句子二次切分。
   固定长度会把「料号 + 规格」拆散，检索命中后缺上下文（见 `examples/compare_chunking.py`）。
2. **物料词典作为关联线索**：多名称/多编码（料号、图号、别名、旧编码）归一到 `canonical_id`；
   切分时把料号写入 chunk 元数据，向量化时把物料线索拼接进文本，强化召回。
3. **两阶段检索**：向量召回候选 → 启发式精排（词面覆盖 + 料号精确命中加权）。
   料号命中给予显著加成，符合「参数精确查询」场景。
4. **可插拔 + 可 mock**：Embedding / VectorStore / LLM / Reranker 均为抽象接口。
   默认 local + memory + heuristic + mock 完全离线；生产可无缝替换为 OpenAI / FAISS / cross-encoder。
5. **引用溯源**：每个答案片段映射到 chunk，输出 `source / section / material_codes / quote`，
   满足企业知识库「可追溯、可核查」要求。
6. **fail fast 配置**：切换真实 provider 但缺密钥时，构造配置即抛 `ConfigError`，避免运行到一半失败。

## 4. 与同类方案的取舍

- 相比 RAGFlow 的重量级文档解析引擎，本项目聚焦「物料知识」场景，用轻量规则保留料号上下文，部署门槛更低。
- 相比 LangChain 的通用 LCEL 链路，本项目显式暴露每阶段接口，便于教学与逐段替换、逐段测试。
