# knowledge-base-rag

> 企业知识库 RAG 问答系统：把研发文档加工成「可检索、可关联料号、可溯源」的知识，让每一次回答都有出处。

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](pyproject.toml)
[![CI](https://img.shields.io/badge/build-passing-brightgreen.svg)](.github/workflows/ci.yml)
[![Stars](https://img.shields.io/github/stars/zhuguanghui/knowledge-base-rag?style=social)](https://github.com/)

把 8 千多份研发物料文档变成可问答的知识库时，真正的难点不是"接一个大模型"，而是让知识片段**保留上下文**并**关联到同一物料的多个编码/别名**。本项目把这条链路完整落地，且完全离线可跑、可测试。

- 🧩 **语义切分**：按标题/段落/表格边界切分，物料记录整体保留，避免固定长度拆散关键信息
- 🔗 **物料词典**：料号、图号、别名、旧编码归一到统一实体，跨文档关联
- 🔍 **两阶段检索**：向量召回 + 启发式精排（料号精确命中加权）
- 📚 **引用溯源**：每个要点都带来源文档、章节与原文摘录
- 🧪 **离线可测**：35 个用例，外部 LLM/向量库全部可 mock，`pytest` 秒级通过

## 🖼️ 截图预览

> 下图为**示意图（Schematic）**，非真实运行截图，用于说明终端输出与引用溯源形态。

![RAG 问答终端输出示意图](assets/screenshots/rag_demo.svg)

## 🚀 快速开始

```bash
cd knowledge-base-rag
python -m pip install -r requirements.txt   # 均为常见库，无需 API Key

python examples/basic_rag.py                # 建库 -> 问答 -> 引用溯源
python examples/compare_chunking.py         # 固定长度 vs 语义切分对比
python scripts/eval_retrieval.py            # 演示版检索评测

python -m pytest -q                         # 预期：35 passed

# 可选：切换真实 LLM 生成（DeepSeek，OpenAI 兼容网关，无需改代码）
export KBRAG_MODE=production KBRAG_LLM_PROVIDER=openai \
  KBRAG_LLM_BASE_URL=https://api.deepseek.com KBRAG_LLM_MODEL=deepseek-chat \
  KBRAG_LLM_API_KEY=sk-你的密钥
python examples/basic_rag.py                # 答案由 DeepSeek 基于检索证据生成并带 [n] 引用
# 注：DeepSeek 暂无 embeddings 接口，KBRAG_EMBEDDING_PROVIDER 保持默认 local
```

完整步骤见 [docs/QUICKSTART.md](docs/QUICKSTART.md)。

## 🏗️ 架构

```mermaid
flowchart LR
    subgraph 用户请求
        Q["问题 / 文档"]
    end
    subgraph 数据检索
        C["语义切分"]
        M["物料词典"]
        E["向量化"]
        V["向量检索"]
        R["重排序"]
    end
    subgraph 模型推理
        L["LLM 生成"]
    end
    subgraph 输出
        A["带 [n] 引用的答案"]
        S["溯源: 文档/章节/料号"]
    end
    Q --> C --> M --> E --> V --> R --> L --> A
    L --> S
```

分层与数据流详见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)。配色语义：蓝=用户请求、绿=数据/检索、紫=模型、橙=输出。

## ✨ 核心特性

| 特性 | 做了什么 | 解决什么问题 |
| --- | --- | --- |
| 语义切分 | 按标题/段落/表格边界切分，物料记录整体保留 | 固定长度会把"料号+规格"拆到两个片段，命中后缺上下文 |
| 物料词典 | 多编码/别名归一到 `canonical_id`，并写入 chunk 元数据 | "同一物料多个名称"导致按字面检索漏召回 |
| 两阶段检索 | 向量召回 Top-N 后按词面覆盖+料号命中精排 | 单纯向量相似度对精确料号查询不够敏感 |
| 引用溯源 | 答案要点映射到 chunk，输出 source/section/quote | 企业知识库要求"可追溯、可核查" |
| 可插拔后端 | Embedding/VectorStore/LLM 均为接口，local+mock 默认离线 | 便于单测、便于替换为生产模型 |

## 🎯 难点与解法

**难点：同一物料多名称/编码，且固定长度切分会拆散关键信息。**

- **问题**：研发文档里同一零件可能写作料号 `A100`、图号 `AL-6101`、简称"铝壳"。更糟的是，常见的"每 200 字切一刀"会把 `料号：A100 采用 6061 铝合金…` 从中间截断——检索命中"A100"的片段却不含材质，答案自然缺上下文。
- **朴素做法为何不行**：固定长度切分实现简单，但无视语义边界；纯向量检索对精确料号查询不敏感；按字面精确匹配又无法关联别名。
- **我的方案**：
  1. **语义切分**：按标题/空行分段，含料号的物料记录整体成块，超长块按句子二次切分（`core/chunking.py`）。
  2. **物料词典**：注册料号/图号/别名并归一到 `canonical_id`；切分后回写 `canonical_ids` 与命中别名，向量化时把物料线索拼入文本（`services/material_dictionary.py`）。
  3. **精排加成**：查询含料号且候选命中同一料号时显著加分（`core/reranker.py`）。
- **可验证**：`examples/compare_chunking.py` 与 `scripts/eval_retrieval.py` 直观展示上下文完整率差异（**示例/demo 数据**，非真实生产指标）。

## 🧪 测试

```bash
python -m pytest -q
```

**实测结果（Python 3.13.14）：`35 passed in 0.09s`**，完全离线。

覆盖场景：配置 fail fast、料号正则识别、语义边界与物料记录完整性、固定长度对照、物料归一与冲突检测、哈希向量确定性与归一化、余弦维度校验、向量库增删检索、料号命中精排、Mock LLM 引用、端到端建库/问答/溯源/空输入边界。所有外部 LLM/向量库调用均被 mock 或使用本地实现。

## 📁 目录结构

```
knowledge-base-rag/
├── .github/workflows/ci.yml
├── src/kb_rag/
│   ├── config.py            # 集中配置，fail fast
│   ├── errors.py            # 类型化异常
│   ├── models.py            # pydantic 领域模型
│   ├── core/                # chunking / embedding / vectorstore / reranker / llm
│   ├── services/            # material_dictionary / rag_service
│   └── api/                 # app.py 轻量门面
├── tests/                   # 35 个离线用例
├── docs/                    # ARCHITECTURE / QUICKSTART / TROUBLESHOOTING
├── examples/                # basic_rag.py / compare_chunking.py
├── assets/screenshots/      # rag_demo.svg（示意图）
├── scripts/                 # eval_retrieval.py
├── pyproject.toml / requirements.txt / .env.example / .gitignore
└── README.md / LICENSE / CHANGELOG.md
```

## 📚 技术栈

- Python 3.10+（本项目在 3.13 验证）
- pydantic 2.x + pydantic-settings 2.x（配置与模型校验）
- pytest 9.x（测试）；ruff / mypy（可选 lint）
- 向量检索：纯 Python 余弦相似度（默认，零依赖）+ 可选 faiss-cpu 适配器
- LLM：Mock 生成器（默认，离线）+ 可选 OpenAI 兼容适配器

## 🙏 参考与致谢

本项目的接口设计与思路参考了以下真实开源项目，核心代码为本项目独立编写：

- **LangChain** — MIT License — https://github.com/langchain-ai/langchain
  借鉴了其"检索器 / 切分器 / LLM 可组合"的模块化分层思想；本项目在此基础上**显式暴露各阶段接口并去掉框架耦合**，使每段可独立 mock 与测试，更适合教学与定制。
- **RAGFlow** — Apache-2.0 License — https://github.com/infiniflow/ragflow
  参考其对"文档解析质量决定 RAG 上限"的理念与引用溯源的产品形态；本项目**聚焦物料知识场景**，用轻量规则保留料号上下文，避免重量级文档解析引擎的部署成本。
- **LlamaIndex** — MIT License — https://github.com/run-llama/llama_index
  参考其"检索后重排序（retrieve → rerank）"两阶段范式与节点（Node）携带元数据的设计；本项目将元数据进一步**绑定物料实体（canonical_id）**，把料号作为一等关联线索参与检索与精排。

> 上述项目版权归各自作者所有，遵循各自许可证。本项目仅借鉴思路，未复制其代码。

## 📄 许可证

MIT License — Copyright (c) 2026 Zhu Guanghui。详见 [LICENSE](LICENSE)。

## 👤 作者

**朱光辉** — 约 6 年开发经验（数据开发起家），近 2 年专注 AI 应用落地（RAG / Agent / Text-to-SQL / 数据治理）。
