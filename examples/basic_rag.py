"""示例：用内置演示文档跑通「建库 -> 问答 -> 打印引用溯源」全流程。

运行：python examples/basic_rag.py
所有组件均为离线实现，无需 API Key。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kb_rag.api.app import KnowledgeBaseApp  # noqa: E402
from kb_rag.models import Document  # noqa: E402
from kb_rag.services.material_dictionary import build_default_dictionary  # noqa: E402
from kb_rag.services.rag_service import RAGService  # noqa: E402

DOCS = [
    Document(
        doc_id="DOC-001",
        title="外壳与密封件物料手册",
        source="examples/material_handbook.md",
        text=(
            "# 铝合金外壳 A100\n"
            "外壳组件（料号：A100，图号 AL-6101）采用 6061 铝合金压铸成型，"
            "表面阳极氧化，用于整机结构支撑。\n\n"
            "## 耐高温密封胶 B205\n"
            "高温胶 SEAL-88（料号 B205）耐温 200 摄氏度，用于接缝密封，固化 24 小时。"
        ),
    ),
    Document(
        doc_id="DOC-002",
        title="质检规范",
        source="examples/qc_spec.md",
        text=(
            "# 装配质检\n"
            "装配铝壳（A100）后需静置 24 小时再质检；"
            "密封胶 B205 的胶层厚度应控制在 0.5 毫米以内。"
        ),
    ),
]


def main() -> None:
    app = KnowledgeBaseApp(RAGService(materials=build_default_dictionary()))
    stats = app.build(DOCS)
    print(f"[建库] 文档 {stats.document_count} 篇 -> 片段 {stats.chunk_count} 个，"
          f"物料关联 {stats.material_link_count} 处")
    print(f"[提示] {stats.demo_note}\n")

    for question in ["A100 铝壳用什么材质？", "密封胶 B205 耐温多少？", "质检前要静置多久？"]:
        answer = app.query(question)
        print(f"问：{question}")
        print(f"答：{answer.answer}")
        print(f"引用：{[c.chunk_id for c in answer.citations]}")
        print(f"物料命中：{answer.material_hits}\n{'-' * 60}")


if __name__ == "__main__":
    main()
