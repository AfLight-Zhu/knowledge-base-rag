# 快速开始

以下命令均可直接复制执行。默认 demo 模式完全离线，无需 API Key。

## 1. 环境

- Python 3.10+（推荐 3.11/3.12，已在 3.13 验证）

## 2. 安装依赖

```bash
cd projects/knowledge-base-rag
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

python -m pip install -r requirements.txt
```

## 3. 配置（可选）

```bash
cp .env.example .env
```

demo 模式无需修改任何配置即可运行。切换到真实服务请参考 `.env.example` 中的注释。

## 4. 运行示例

```bash
# 端到端：建库 -> 问答 -> 引用溯源
python examples/basic_rag.py

# 对比固定长度切分 vs 语义切分
python examples/compare_chunking.py

# 演示版检索评测
python scripts/eval_retrieval.py
```

## 5. 运行测试

```bash
python -m pytest -q
```

预期输出：`35 passed`（耗时 < 1 秒，完全离线）。

## 6. 在代码中调用

```python
from kb_rag.services.rag_service import RAGService
from kb_rag.models import Document
from kb_rag.services.material_dictionary import build_default_dictionary

service = RAGService(materials=build_default_dictionary())
service.ingest([Document(doc_id="D1", text="料号：A100 采用铝合金材质")])
answer = service.ask("A100 是什么材质")
print(answer.answer)
print([c.source for c in answer.citations])
```

> 源码通过 `src/kb_rag` 导入；在仓库根目录运行示例/测试时脚本已自动把 `src` 加入路径。
> 若在外部导入，可执行 `pip install -e .`。
