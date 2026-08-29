from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors

from .mahalanobis import (
    MahalanobisModel,
    RelativeMahalanobisModel,
    fit_mahalanobis,
    fit_relative_mahalanobis,
)


ScoreFn = Callable[[np.ndarray], np.ndarray]


@dataclass
class OutlierScorer:
    name: str
    score: ScoreFn  # higher = more suspicious


def cosine_distance_to_centroid(reference: np.ndarray) -> OutlierScorer:
    centroid = reference.mean(axis=0)
    cnorm = np.linalg.norm(centroid) + 1e-12

    def _score(x: np.ndarray) -> np.ndarray:
        xnorm = np.linalg.norm(x, axis=1) + 1e-12
        sim = (x @ centroid) / (xnorm * cnorm)
        return 1.0 - sim

    return OutlierScorer("cosine_distance", _score)


def knn_distance(reference: np.ndarray, k: int = 5) -> OutlierScorer:
    k = min(k, len(reference))
    nn = NearestNeighbors(n_neighbors=k, metric="euclidean").fit(reference)

    def _score(x: np.ndarray) -> np.ndarray:
        dists, _ = nn.kneighbors(x)
        return dists.mean(axis=1)

    return OutlierScorer(f"knn_distance_k{k}", _score)


def lof_scores(reference: np.ndarray, n_neighbors: int = 10) -> OutlierScorer:
    n_neighbors = min(n_neighbors, max(2, len(reference) - 1))
    lof = LocalOutlierFactor(
        n_neighbors=n_neighbors,
        novelty=True,
        contamination="auto",
    )
    lof.fit(reference)

    def _score(x: np.ndarray) -> np.ndarray:
        return -lof.decision_function(x)

    return OutlierScorer(f"lof_k{n_neighbors}", _score)


def isolation_forest_scores(reference: np.ndarray, random_state: int = 0) -> OutlierScorer:
    iso = IsolationForest(random_state=random_state, contamination="auto")
    iso.fit(reference)

    def _score(x: np.ndarray) -> np.ndarray:
        return -iso.decision_function(x)

    return OutlierScorer("isolation_forest", _score)


def mahalanobis_scorer(reference: np.ndarray, n_components: int = 8) -> tuple[OutlierScorer, MahalanobisModel]:
    model = fit_mahalanobis(reference, n_components=n_components)
    return OutlierScorer(f"mahalanobis_pca{model.n_components}", model.score), model


def relative_mahalanobis_scorer(
    reference: np.ndarray,
    background: np.ndarray,
    n_components: int = 8,
) -> tuple[OutlierScorer, RelativeMahalanobisModel]:
    model = fit_relative_mahalanobis(reference, background, n_components=n_components)
    return OutlierScorer(f"relative_mahalanobis_pca{model.n_components}", model.score), model


def build_baseline_suite(
    reference: np.ndarray,
    n_components: int = 8,
    background: np.ndarray | None = None,
) -> list[OutlierScorer]:
    mahal, _ = mahalanobis_scorer(reference, n_components=n_components)
    scorers = [
        mahal,
        cosine_distance_to_centroid(reference),
        knn_distance(reference),
        lof_scores(reference),
        isolation_forest_scores(reference),
    ]
    if background is not None and len(background) >= 3:
        rel, _ = relative_mahalanobis_scorer(reference, background, n_components=n_components)
        scorers.insert(1, rel)
    return scorers
