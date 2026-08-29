from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


@dataclass
class RankingMetrics:
    auroc: float
    auprc: float
    recall_at_1pct: float
    recall_at_5pct: float
    recall_at_10pct: float
    n_pos: int
    n_neg: int

    def as_dict(self) -> dict[str, float | int]:
        return {
            "auroc": self.auroc,
            "auprc": self.auprc,
            "recall_at_1pct": self.recall_at_1pct,
            "recall_at_5pct": self.recall_at_5pct,
            "recall_at_10pct": self.recall_at_10pct,
            "n_incorrect": self.n_pos,
            "n_correct": self.n_neg,
        }


def recall_at_fraction(y_true: np.ndarray, scores: np.ndarray, fraction: float) -> float:
    """
    Fraction of positive (incorrect) examples captured among the top-scoring
    `fraction` of all examples. Higher score = more suspicious.
    """
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores)
    n = len(y_true)
    if n == 0 or y_true.sum() == 0:
        return float("nan")
    k = max(1, int(np.ceil(fraction * n)))
    order = np.argsort(-scores)
    top = y_true[order[:k]]
    return float(top.sum() / y_true.sum())


def evaluate_outlier_ranking(y_incorrect: np.ndarray, scores: np.ndarray) -> RankingMetrics:
    """
    y_incorrect: 1 if evidence is incorrect/suspicious, 0 if correct DM-present.
    scores: higher = more suspicious.
    """
    y = np.asarray(y_incorrect).astype(int)
    s = np.asarray(scores, dtype=float)
    n_pos = int(y.sum())
    n_neg = int((1 - y).sum())
    if n_pos == 0 or n_neg == 0:
        auroc = float("nan")
        auprc = float("nan")
    else:
        auroc = float(roc_auc_score(y, s))
        auprc = float(average_precision_score(y, s))
    return RankingMetrics(
        auroc=auroc,
        auprc=auprc,
        recall_at_1pct=recall_at_fraction(y, s, 0.01),
        recall_at_5pct=recall_at_fraction(y, s, 0.05),
        recall_at_10pct=recall_at_fraction(y, s, 0.10),
        n_pos=n_pos,
        n_neg=n_neg,
    )
