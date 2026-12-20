"""Metric definitions. Every number shown in the UI is computed here from real data.

Definitions (also documented in AGENTS.md and on the Learn page)
-----------------------------------------------------------------
* **Feature reduction %** = (1 - reduced_features / original_features) x 100.
  It counts features only and says NOTHING about how much information is kept.
* **Explained variance ratio** (PCA) = eigenvalue_i / total variance.
* **Reconstruction MSE** = mean over samples and features of (x - x_hat)^2,
  measured in the UNSCALED feature space, with x_hat UNCLIPPED. PCA only.
* **Trustworthiness** (Venna & Kaski) in [0, 1]: how many of each point's k
  nearest neighbours in the embedding were also near in the original space.
  Computed against the preprocessed full-dimensional features. Not accuracy.
* **KL divergence** is t-SNE's own objective; it is not comparable across
  methods or across different perplexities / datasets.
* **Silhouette** uses the dataset's KNOWN labels on the embedding. It measures
  class separation in the picture, NOT classification accuracy.
"""
from __future__ import annotations

import numpy as np
from sklearn.manifold import trustworthiness
from sklearn.metrics import silhouette_score


def feature_reduction_pct(original: int, reduced: int) -> float:
    return float((1.0 - reduced / original) * 100.0)


def reconstruction_mse(X: np.ndarray, X_hat: np.ndarray) -> float:
    """Dataset-level MSE. Accumulates in float64; never clips ``X_hat``."""
    d = np.asarray(X, dtype=np.float64) - np.asarray(X_hat, dtype=np.float64)
    return float(np.mean(d * d))


def per_sample_mse(X: np.ndarray, X_hat: np.ndarray) -> np.ndarray:
    d = np.asarray(X, dtype=np.float64) - np.asarray(X_hat, dtype=np.float64)
    return np.mean(d * d, axis=1)


def trustworthiness_score(X_high: np.ndarray, X_low: np.ndarray, n_neighbors: int = 5) -> tuple[float | None, int | None]:
    """Return ``(score, k_used)``. k is clamped because sklearn needs k < n/2."""
    n = X_high.shape[0]
    k = min(n_neighbors, (n - 1) // 2)
    if k < 1:
        return None, None
    return float(trustworthiness(X_high, X_low, n_neighbors=k)), k


def silhouette_by_labels(X_low: np.ndarray, labels: np.ndarray | None) -> float | None:
    if labels is None:
        return None
    n_classes = len(np.unique(labels))
    if n_classes < 2 or n_classes >= len(labels):
        return None
    return float(silhouette_score(X_low, labels))


def components_for_variance(cumulative: np.ndarray, targets=(0.90, 0.95, 0.99)) -> dict[str, dict]:
    """Smallest k with cumulative explained variance >= target (None if never reached)."""
    out: dict[str, dict] = {}
    for t in targets:
        hit = np.flatnonzero(cumulative >= t - 1e-12)
        out[f"{int(round(t * 100))}"] = {"components": int(hit[0]) + 1 if len(hit) else None,
                                         "variance_at_k": float(cumulative[hit[0]]) if len(hit) else None}
    return out
