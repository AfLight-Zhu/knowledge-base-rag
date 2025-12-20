"""重排序器：对初检候选做二次打分。

- ``Reranker``：抽象接口；
- ``HeuristicReranker``：纯 Python 启发式（词面重合 + 料号精确命中加权），
  作为 cross-encoder 的离线近似，便于演示"召回 -> 精排"两阶段。
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod

from ..models import ScoredChunk
from .chunking import detect_material_codes

_WORD_RE = re.compile(r"[A-Za-z0-9]+|[\u4e00-\u9fff]")


class Reranker(ABC):
    """重排序接口。"""

    @abstractmethod
    def rerank(self, query: str, candidates: list[ScoredChunk]) -> list[ScoredChunk]:
        """输入初检候选，输出精排后的候选。"""


def _tokens(text: str) -> set[str]:
    raw = _WORD_RE.findall(text.lower())
    tokens = set(raw)
    tokens |= {a + b for a, b in zip(raw, raw[1:]) if re.match(r"[\u4e00-\u9fff]", a)}
    return tokens


class HeuristicReranker(Reranker):
    """启发式精排：综合向量分、词面覆盖率与料号命中。

    打分 = 0.65 * 归一化向量分 + 0.25 * 词面覆盖率 + 0.10 * 料号命中奖励
    """

    def __init__(self, semantic_weight: float = 0.65, code_boost: float = 0.30) -> None:
        if not 0.0 <= semantic_weight <= 1.0:
            raise ValueError("semantic_weight 必须在 [0, 1]")
        if code_boost < 0.0:
            raise ValueError("code_boost 不能为负")
        self.semantic_weight = semantic_weight
        self.code_boost = code_boost

    def rerank(self, query: str, candidates: list[ScoredChunk]) -> list[ScoredChunk]:
        if not candidates:
            return []
        q_tokens = _tokens(query)
        q_codes = set(detect_material_codes(query))

        rescored: list[ScoredChunk] = []
        for cand in candidates:
            text = f"{cand.chunk.section} {cand.chunk.text} {' '.join(cand.chunk.material_codes)}"
            c_tokens = _tokens(text)
            coverage = len(q_tokens & c_tokens) / len(q_tokens) if q_tokens else 0.0
            c_codes = set(cand.chunk.material_codes)
            code_hit = 1.0 if (q_codes and q_codes & c_codes) else 0.0
            # 直接使用原始向量分（截断到 [0,1]）：避免 per-query min-max 归一化在
            # 分差极小时放大噪声；料号精确命中给显著加成，体现"物料线索优先"。
            semantic = max(0.0, min(1.0, cand.score))
            final = (
                self.semantic_weight * semantic
                + (1 - self.semantic_weight) * 0.7 * coverage
                + self.code_boost * code_hit
            )
            rescored.append(ScoredChunk(chunk=cand.chunk, score=round(final, 6), stage="rerank"))
        rescored.sort(key=lambda s: s.score, reverse=True)
        return rescored


class IdentityReranker(Reranker):
    """直通重排（测试基线）：保持原顺序与分数。"""

    def rerank(self, query: str, candidates: list[ScoredChunk]) -> list[ScoredChunk]:
        return list(candidates)
