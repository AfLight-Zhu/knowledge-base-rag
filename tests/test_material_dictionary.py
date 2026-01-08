"""物料词典测试：多名称/多编码归一、冲突检测、文本匹配。"""

import pytest

from kb_rag.errors import DocumentError
from kb_rag.services.material_dictionary import (
    MaterialDictionary,
    MaterialEntry,
    normalize_key,
)


def test_normalize_key() -> None:
    assert normalize_key(" AL-6101 ") == "al6101"
    assert normalize_key("高温 胶_88") == "高温胶88"


def test_canonicalize_multi_names(materials) -> None:
    assert materials.canonicalize("A100") == "MAT-A100"
    assert materials.canonicalize("铝壳") == "MAT-A100"
    assert materials.canonicalize("SEAL-88") == "MAT-B205"
    assert materials.canonicalize("不存在的料号") is None


def test_match_text_returns_ordered_unique(materials) -> None:
    hits = materials.match_text("A100 铝壳与 SEAL-88 配合使用，再检查 A100")
    assert hits == ["MAT-A100", "MAT-B205"]


def test_conflict_detected(custom_materials) -> None:
    with pytest.raises(DocumentError):
        custom_materials.register(
            MaterialEntry(canonical_id="X-2", name="别的", codes={"6201"})
        )


def test_empty_canonical_id_rejected() -> None:
    with pytest.raises(DocumentError):
        MaterialDictionary([MaterialEntry(canonical_id="", name="x")])


def test_alias_map(custom_materials) -> None:
    mapping = custom_materials.alias_map()
    assert "6201" in mapping["X-1"]
    assert len(custom_materials) == 1
