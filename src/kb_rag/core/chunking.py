"""语义切分器。

核心观点：固定长度切分会把"料号 + 规格 + 别名"这类关键上下文拆散，
导致检索片段失去指代、召回质量下降。本模块按"结构边界（标题/段落/表格）
优先 + 物料记录整体保留 + 超长块按句子二次切分"的策略生成片段。

同时提供 ``FixedLengthChunker`` 作为对照组，便于在文档与测试中直观展示差异。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

from ..errors import ChunkError, DocumentError
from ..models import Chunk, Document

# 料号/图号/料号标签的常见写法（可用环境变量思路扩展，此处以常量给出默认集合）
CODE_PATTERNS: tuple[str, ...] = (
    r"\b[A-Z]{1,4}-?\d{3,8}\b",          # A100 / MAT-12345 / AL-6101
    r"\b料号[:：]\s*([A-Za-z0-9\-]+)",    # 料号：A100
    r"\b图号[:：]\s*([A-Za-z0-9\-]+)",    # 图号：AL-6101
    r"\bP/?N[:：]\s*([A-Za-z0-9\-]+)",    # P/N: A100
    r"\b\d{6,10}\b",                      # 纯数字料号
)
_COMPILED = [re.compile(p) for p in CODE_PATTERNS]

# 结构化标题：Markdown # / 中文章标题 / 数字编号标题
HEADING_RE = re.compile(r"^(#{1,6}\s+\S|第[一二三四五六七八九十\d]+[章节条]\s*\S|\d+(?:\.\d+)*\s+\S)")
SENT_END_RE = re.compile(r"(?<=[。！？；!?;])\s*|\n+")


@dataclass
class _Block:
    """结构块：切分的最小语义单元。"""

    text: str
    heading: str = ""
    is_material_record: bool = False


def detect_material_codes(text: str) -> list[str]:
    """从文本中抽取料号/图号，去重并保持出现顺序。"""
    found: list[str] = []
    for pattern in _COMPILED:
        for match in pattern.finditer(text):
            token = match.group(1) if pattern.groups else match.group(0)
            token = token.strip()
            if token and token not in found:
                found.append(token)
    return found


def _split_blocks(text: str) -> list[_Block]:
    """按空行/标题行把正文切成结构块，并标记含料号的物料记录块。"""
    raw_lines = [line.rstrip() for line in text.splitlines()]
    blocks: list[_Block] = []
    buf: list[str] = []
    current_heading = ""

    def flush() -> None:
        nonlocal buf
        content = "\n".join(line for line in buf if line.strip()).strip()
        if content:
            blocks.append(
                _Block(
                    text=content,
                    heading=current_heading,
                    is_material_record=bool(detect_material_codes(content)),
                )
            )
        buf = []

    for line in raw_lines:
        if HEADING_RE.match(line.strip()):
            flush()
            current_heading = line.strip().lstrip("#").strip()
            buf.append(line)
            continue
        if not line.strip():
            flush()
            continue
        buf.append(line)
    flush()
    if not blocks:
        raise DocumentError("文档正文切分后为空")
    return blocks


def _split_sentences(text: str, max_chars: int) -> list[str]:
    """超长块按句子边界切分，尽量不切碎句子。"""
    parts = [p.strip() for p in SENT_END_RE.split(text) if p and p.strip()]
    chunks: list[str] = []
    buf = ""
    for part in parts:
        candidate = part if not buf else f"{buf}{'。' if buf[-1] not in '。！？；!?;' else ''}{part}"
        if len(candidate) <= max_chars:
            buf = candidate
        else:
            if buf:
                chunks.append(buf)
            # 单句仍超长：按字符硬切（保底，避免死循环）
            if len(part) > max_chars:
                for i in range(0, len(part), max_chars):
                    chunks.append(part[i : i + max_chars])
                buf = ""
            else:
                buf = part
    if buf:
        chunks.append(buf)
    return chunks


class SemanticChunker:
    """结构化 + 语义边界切分器。

    Args:
        max_chars: 片段最大字符数预算。
        min_chars: 小于该长度的相邻片段会尝试合并，避免碎片。
    """

    def __init__(self, max_chars: int = 700, min_chars: int = 120) -> None:
        if max_chars <= 0 or min_chars < 0 or min_chars >= max_chars:
            raise ChunkError("切分参数非法", detail=f"max={max_chars}, min={min_chars}")
        self.max_chars = max_chars
        self.min_chars = min_chars

    def chunk(self, document: Document) -> list[Chunk]:
        """把一个文档切分为带物料线索的片段列表。"""
        blocks = _split_blocks(document.text)
        groups: list[tuple[str, list[str]]] = []  # (heading, [text,...])
        heading = ""
        buf: list[str] = []

        def flush() -> None:
            nonlocal buf
            if buf:
                groups.append((heading, ["\n".join(buf)]))
                buf = []

        for block in blocks:
            if block.heading and block.heading != heading:
                flush()
                heading = block.heading
            # 物料记录整体保留：不与其他块合并，单独成组
            if block.is_material_record:
                flush()
                groups.append((heading, [block.text]))
                continue
            candidate_len = len("\n".join(buf + [block.text])) if buf else len(block.text)
            if buf and candidate_len > self.max_chars:
                flush()
            buf.append(block.text)
        flush()

        chunks: list[Chunk] = []
        seq = 0
        for group_heading, texts in groups:
            for text in texts:
                pieces = (
                    [text]
                    if len(text) <= self.max_chars
                    else _split_sentences(text, self.max_chars)
                )
                for piece in pieces:
                    seq += 1
                    codes = detect_material_codes(piece)
                    chunks.append(
                        Chunk(
                            chunk_id=f"{document.doc_id}-c{seq:03d}",
                            doc_id=document.doc_id,
                            text=piece,
                            source=document.source,
                            section=group_heading,
                            material_codes=codes,
                            aliases=[],  # 由物料词典在关联阶段填充
                            char_count=len(piece),
                        )
                    )

        # 合并过小的相邻非物料片段，减少碎片
        return self._merge_small(chunks)

    def _merge_small(self, chunks: list[Chunk]) -> list[Chunk]:
        """合并过小的相邻片段（不跨标题、不合并物料记录块）。"""
        if len(chunks) < 2:
            return chunks
        merged: list[Chunk] = []
        for chunk in chunks:
            if (
                merged
                and chunk.char_count < self.min_chars
                and not chunk.material_codes
                and merged[-1].section == chunk.section
                and merged[-1].char_count + chunk.char_count <= self.max_chars
            ):
                prev = merged[-1]
                prev.text = f"{prev.text}\n{chunk.text}"
                prev.char_count = len(prev.text)
                prev.material_codes = list(dict.fromkeys(prev.material_codes + chunk.material_codes))
            else:
                merged.append(chunk)
        return merged

    def chunk_many(self, documents: Iterable[Document]) -> list[Chunk]:
        """批量切分。"""
        result: list[Chunk] = []
        for doc in documents:
            result.extend(self.chunk(doc))
        return result


class FixedLengthChunker:
    """对照组：朴素固定长度切分（无语义边界）。

    仅用于演示/评测，说明为何它会拆散料号与关键上下文。生产链路不使用。
    """

    def __init__(self, length: int = 200) -> None:
        if length <= 0:
            raise ChunkError("length 必须为正")
        self.length = length

    def chunk(self, document: Document) -> list[Chunk]:
        """按字符硬切，不感知句子/段落/料号。"""
        text = document.text
        chunks: list[Chunk] = []
        for i, start in enumerate(range(0, len(text), self.length), start=1):
            piece = text[start : start + self.length]
            chunks.append(
                Chunk(
                    chunk_id=f"{document.doc_id}-f{i:03d}",
                    doc_id=document.doc_id,
                    text=piece,
                    source=document.source,
                    material_codes=detect_material_codes(piece),
                    char_count=len(piece),
                )
            )
        return chunks
