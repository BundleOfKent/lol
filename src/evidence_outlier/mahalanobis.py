from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA


@dataclass
class MahalanobisModel:
    """PCA + shrinkage-covariance Mahalanobis distance for small-n reference sets."""

    pca: PCA
    mean: np.ndarray
    precision: np.ndarray  # inverse covariance in PCA space
    n_components: int
    shrinkage: str

    def squared_distance(self, x: np.ndarray) -> np.ndarray:
        z = self.pca.transform(x)
        delta = z - self.mean
        left = delta @ self.precision
        return np.sum(left * delta, axis=1)

    def score(self, x: np.ndarray) -> np.ndarray:
        """Higher score = more outlier-like."""
        return np.sqrt(np.maximum(self.squared_distance(x), 0.0))


@dataclass
class RelativeMahalanobisModel:
    """
    Relative Mahalanobis (Podolskiy-style): MD_class - MD_background in a shared PCA space.
    Higher score = more class-outlier relative to background.
    """

    pca: PCA
    class_mean: np.ndarray
    class_precision: np.ndarray
    bg_mean: np.ndarray
    bg_precision: np.ndarray
    n_components: int

    def score(self, x: np.ndarray) -> np.ndarray:
        z = self.pca.transform(x)
        d_class = _batch_mahalanobis2(z, self.class_mean, self.class_precision)
        d_bg = _batch_mahalanobis2(z, self.bg_mean, self.bg_precision)
        return np.sqrt(np.maximum(d_class, 0.0)) - np.sqrt(np.maximum(d_bg, 0.0))


def _batch_mahalanobis2(z: np.ndarray, mean: np.ndarray, precision: np.ndarray) -> np.ndarray:
    delta = z - mean
    left = delta @ precision
    return np.sum(left * delta, axis=1)


def fit_mahalanobis(
    reference: np.ndarray,
    n_components: int = 8,
    random_state: int = 0,
) -> MahalanobisModel:
    n, d = reference.shape
    n_components = int(max(1, min(n_components, n - 1, d)))
    pca = PCA(n_components=n_components, random_state=random_state)
    z = pca.fit_transform(reference)
    mean = z.mean(axis=0)
    lw = LedoitWolf().fit(z)
    precision = lw.get_precision()
    return MahalanobisModel(
        pca=pca,
        mean=mean,
        precision=precision,
        n_components=n_components,
        shrinkage="ledoit_wolf",
    )


def fit_relative_mahalanobis(
    reference: np.ndarray,
    background: np.ndarray,
    n_components: int = 8,
    random_state: int = 0,
) -> RelativeMahalanobisModel:
    """Fit shared PCA on reference∪background, then class- and background-conditionals."""
    n_ref = len(reference)
    stacked = np.vstack([reference, background])
    n, d = stacked.shape
    n_components = int(max(1, min(n_components, n_ref - 1, len(background) - 1, d)))
    pca = PCA(n_components=n_components, random_state=random_state)
    z_all = pca.fit_transform(stacked)
    z_ref = z_all[:n_ref]
    z_bg = z_all[n_ref:]
    class_mean = z_ref.mean(axis=0)
    bg_mean = z_bg.mean(axis=0)
    class_precision = LedoitWolf().fit(z_ref).get_precision()
    bg_precision = LedoitWolf().fit(z_bg).get_precision()
    return RelativeMahalanobisModel(
        pca=pca,
        class_mean=class_mean,
        class_precision=class_precision,
        bg_mean=bg_mean,
        bg_precision=bg_precision,
        n_components=n_components,
    )
