# 常见问题排查

## Q1：`python -m pytest` 报 `ModuleNotFoundError: No module named 'kb_rag'`

确认在仓库根目录运行；`tests/conftest.py` 已将 `src` 加入 `sys.path`。
如需在任意位置导入，执行 `pip install -e .`。

## Q2：pytest 加载第三方插件报错（如 langsmith 缺依赖）

环境中若装了 langsmith 但缺 httpx/requests，可在测试时禁用插件自动加载：

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q
# Windows PowerShell
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD=1; python -m pytest -q
```

本项目核心测试不依赖任何 pytest 插件。

## Q3：切换到 openai provider 后启动报 `ConfigError`

demo 模式禁止 openai provider。请使用默认 `KBRAG_MODE=demo`，或设置
`KBRAG_MODE=production` 且提供真实的 `KBRAG_LLM_API_KEY`（切勿提交密钥）。

## Q4：检索结果为空 / 答案说"未检索到"

确认已先调用 `ingest()` 建库；空库时 `ask()` 会返回"未检索到"并附空引用，属预期行为。

## Q5：为什么用哈希向量而不是语义模型？

demo 模式优先保证「离线、零依赖、可复现」。哈希向量是确定性的近似表征，足以演示检索/精排链路；
生产环境可把 `embedding_provider` 换成真实语义模型，调用方无需改动（见 ARCHITECTURE.md 决策 4）。

## Q6：料号没被识别成物料线索怎么办？

`core/chunking.py` 的 `CODE_PATTERNS` 定义了默认料号正则；真实项目可按企业编码规则扩展该列表。
物料别名通过 `MaterialDictionary.register()` 注册，命中后写入 chunk 的 `canonical_ids`。
