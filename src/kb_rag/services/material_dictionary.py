"""物料词典：把同一物料的多个编码/别名归一到统一 canonical_id。

痛点：研发文档里同一物料可能写作料号、图号、简称、英文代号甚至旧编码，
直接按字面检索会漏召回。词典把这些"关联线索"映射到同一实体，
切分与检索阶段都携带 canonical_id，从而把分散在多个文档的片段关联起来。
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field

from ..errors import DocumentError


@dataclass
class MaterialEntry:
    """一个物料实体的词典条目。"""

    canonical_id: str
    name: str
    codes: set[str] = field(default_factory=set)
    aliases: set[str] = field(default_factory=set)

    def all_keys(self) -> set[str]:
        """返回可用于匹配的全部字面键（规范化后）。"""
        keys = {self.canonical_id, self.name}
        keys |= self.codes
        keys |= self.aliases
        return {normalize_key(k) for k in keys if k}


def normalize_key(value: str) -> str:
    """规范化字面键：去除空白、统一大小写与常见分隔符。"""
    value = value.strip().lower()
    value = re.sub(r"[\s_\-/·]+", "", value)
    return value


class MaterialDictionary:
    """物料词典，支持注册、批量匹配与片段关联。"""

    def __init__(self, entries: list[MaterialEntry] | None = None) -> None:
        self._entries: dict[str, MaterialEntry] = {}
        self._index: dict[str, str] = {}  # normalize_key -> canonical_id
        for entry in entries or []:
            self.register(entry)

    def register(self, entry: MaterialEntry) -> None:
        """注册一个物料实体；冲突的字面键以先注册者为准并抛错。"""
        if not entry.canonical_id.strip():
            raise DocumentError("canonical_id 不能为空")
        for key in entry.all_keys():
            owner = self._index.get(key)
            if owner and owner != entry.canonical_id:
                raise DocumentError(
                    "物料字面键冲突",
                    detail=f"'{key}' 同时指向 {owner} 与 {entry.canonical_id}",
                )
        self._entries[entry.canonical_id] = entry
        for key in entry.all_keys():
            self._index[key] = entry.canonical_id

    def canonicalize(self, token: str) -> str | None:
        """把一个字面 token 归一到 canonical_id，未命中返回 None。"""
        return self._index.get(normalize_key(token))

    def match_text(self, text: str) -> list[str]:
        """返回文本中命中的全部 canonical_id（去重、保持出现顺序）。"""
        lowered = normalize_key(text)
        hits: list[str] = []
        for key, cid in self._index.items():
            if key and key in lowered and cid not in hits:
                hits.append(cid)
        return hits

    def lookup(self, canonical_id: str) -> MaterialEntry:
        """按 canonical_id 取回条目。"""
        try:
            return self._entries[canonical_id]
        except KeyError as exc:
            raise DocumentError("物料不存在", detail=canonical_id) from exc

    def alias_map(self) -> dict[str, list[str]]:
        """导出 canonical_id -> 全部字面键，便于调试与可视化。"""
        result: dict[str, list[str]] = defaultdict(list)
        for cid, entry in self._entries.items():
            result[cid] = sorted(entry.all_keys())
        return dict(result)

    def __len__(self) -> int:
        return len(self._entries)


def build_default_dictionary() -> MaterialDictionary:
    """构造演示用物料词典（示例数据，非真实物料）。"""
    return MaterialDictionary(
        [
            MaterialEntry(
                canonical_id="MAT-A100",
                name="铝合金外壳",
                codes={"A100", "AL-6101"},
                aliases={"铝壳", "外壳组件", "al housing"},
            ),
            MaterialEntry(
                canonical_id="MAT-B205",
                name="耐高温密封胶",
                codes={"B205", "SEAL-88"},
                aliases={"密封胶", "高温胶", "sealant 88"},
            ),
        ]
    )
