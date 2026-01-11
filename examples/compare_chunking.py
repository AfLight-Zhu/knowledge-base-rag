"""示例：对比「固定长度切分」与「语义切分」对料号上下文的保留差异。

运行：python examples/compare_chunking.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kb_rag.core.chunking import FixedLengthChunker, SemanticChunker  # noqa: E402
from kb_rag.models import Document  # noqa: E402

TEXT = (
    "# 料号与规格说明\n"
    "外壳组件（料号：A100，图号 AL-6101）采用 6061 铝合金压铸成型，"
    "表面做阳极氧化处理，用于整机结构支撑，装配扭矩为 8 牛米。\n\n"
    "## 密封件\n"
    "高温胶 SEAL-88（料号 B205）耐温 200 摄氏度。"
)


def main() -> None:
    doc = Document(doc_id="DOC-CMP", text=TEXT, source="examples/compare.md")
    fixed = FixedLengthChunker(length=40).chunk(doc)
    semantic = SemanticChunker(max_chars=200, min_chars=40).chunk(doc)

    print(f"固定长度切分：{len(fixed)} 个片段")
    for c in fixed:
        flag = "  <-- 料号与描述被拆散" if "A100" in c.text and "铝合金" not in c.text else ""
        print(f"  [{c.chunk_id}] {c.text!r}{flag}")

    print(f"\n语义切分：{len(semantic)} 个片段")
    for c in semantic:
        print(f"  [{c.chunk_id}] 章节={c.section!r} 料号={c.material_codes}")
        print(f"      {c.text[:70]}…")

    print(
        "\n结论：固定长度会把 '料号：A100' 与其材质/装配描述拆到不同片段，"
        "导致检索命中后缺乏上下文；语义切分按标题/段落边界并整体保留物料记录。"
    )


if __name__ == "__main__":
    main()
