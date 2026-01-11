"""脚本：演示版检索评测（示例数据）。

对比固定长度切分与语义切分在"料号上下文完整率"上的差异。
产出为示例/demo 数据，用于说明评测方法，不代表真实生产指标。

运行：python scripts/eval_retrieval.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kb_rag.core.chunking import FixedLengthChunker, SemanticChunker  # noqa: E402
from kb_rag.models import Document  # noqa: E402

# 示例评测集：每个问题期望命中的料号上下文关键词
CASES = [
    ("A100 的材质", "A100", "铝合金"),
    ("SEAL-88 耐温", "SEAL-88", "耐温"),
]

DOC = Document(
    doc_id="EVAL-001",
    text=(
        "# 物料记录\n"
        "料号：A100，图号 AL-6101，采用 6061 铝合金压铸成型，用于结构支撑。\n\n"
        "## 密封胶\n"
        "料号 B205（别名 SEAL-88）耐温 200 摄氏度，固化 24 小时。"
    ),
    source="examples/eval_corpus.md",
)


def context_complete_rate(chunks, keyword: str, context: str) -> float:
    """含 keyword 的片段中，同时含 context 的比例。"""
    hit = [c for c in chunks if keyword.lower() in c.text.lower()]
    if not hit:
        return 0.0
    return sum(context in c.text for c in hit) / len(hit)


def main() -> None:
    fixed = FixedLengthChunker(length=25).chunk(DOC)
    semantic = SemanticChunker(max_chars=200, min_chars=30).chunk(DOC)
    print("示例/demo 评测数据（非真实生产指标）：\n")
    print(f"{'问题':<16}{'固定长度':>10}{'语义切分':>10}")
    for question, keyword, context in CASES:
        f = context_complete_rate(fixed, keyword, context)
        s = context_complete_rate(semantic, keyword, context)
        print(f"{question:<16}{f:>9.0%}{s:>10.0%}")
    print("\n说明：语义切分让料号与上下文保留在同一片段，避免关键信息被切开。")


if __name__ == "__main__":
    main()
