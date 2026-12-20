"""Reusable preprocessing pipeline.

Order of operations (each step is reported back to the user in ``info``):

1. Convert to float32 and treat +/-inf as missing.
2. Drop features that are entirely missing.
3. Median-impute remaining missing values (per feature).
4. Optionally drop constant features (kept for image data so the pixel grid
   stays intact and eigen-images / reconstructions can be drawn).
5. Optionally drop duplicate rows (first occurrence kept).
6. Optionally scale: ``standard`` (z-score), ``minmax`` (0-1) or ``none``.
7. Verify every value is finite.

Labels and row identifiers are never transformed, only filtered alongside rows.
Both the unscaled (imputed) and the scaled matrix are returned: reconstruction
error must be measured in the *unscaled* space (see ``reverse_scaling``).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from services.datasets import Dataset, MIN_SAMPLES
from utils.errors import ValidationError


@dataclass
class PreprocessConfig:
    scaling: str = "none"                # none | standard | minmax
    drop_duplicates: bool = False
    drop_constant: bool = True


@dataclass
class PreprocessResult:
    X: np.ndarray                        # scaled, finite
    X_unscaled: np.ndarray               # imputed, finite, before scaling (same object as X when scaling == none)
    row_ids: np.ndarray
    labels: np.ndarray | None
    feature_names: list[str]
    scaler: Any | None
    info: dict[str, Any] = field(default_factory=dict)

    def reverse_scaling(self, X_scaled: np.ndarray) -> np.ndarray:
        """Undo the scaler so errors are measured in the original (normalised-pixel) units."""
        return X_scaled if self.scaler is None else self.scaler.inverse_transform(X_scaled)


def preprocess(ds: Dataset, cfg: PreprocessConfig, task: str = "pca") -> PreprocessResult:
    X = np.asarray(ds.X, dtype=np.float32)
    n0, p0 = X.shape
    names = np.array(ds.feature_names)
    row_ids = ds.row_ids
    labels = ds.y
    removed: list[dict[str, str]] = []
    notes: list[str] = []

    bad = ~np.isfinite(X)
    n_inf = int(np.isinf(X).sum())
    if bad.any():
        X = X.copy()                     # never mutate the caller's array
        X[bad] = np.nan
        if n_inf:
            notes.append(f"{n_inf} infinite value(s) were treated as missing.")
    n_missing = int(np.isnan(X).sum())
    feats_missing = int((np.isnan(X).sum(axis=0) > 0).sum())

    keep = np.ones(p0, bool)
    all_missing = np.isnan(X).all(axis=0)
    for j in np.flatnonzero(all_missing):
        removed.append({"feature": str(names[j]), "reason": "all values missing"})
    keep &= ~all_missing

    # Median imputation (per feature) for features that still contain NaN.
    with_nan = np.flatnonzero(np.isnan(X).any(axis=0) & keep)
    if len(with_nan):
        med = np.nanmedian(X[:, with_nan], axis=0)
        sub = X[:, with_nan]
        r, c = np.nonzero(np.isnan(sub))
        sub[r, c] = med[c]
        X[:, with_nan] = sub

    if cfg.drop_constant and not ds.is_image:
        valid = np.flatnonzero(keep)
        rng_ = X[:, valid].max(axis=0) - X[:, valid].min(axis=0)
        for j in valid[rng_ == 0]:
            removed.append({"feature": str(names[j]), "reason": "constant value"})
            keep[j] = False
    if not keep.all():
        X = X[:, keep]
        names = names[keep]

    if cfg.drop_duplicates:
        dup = pd.DataFrame(X).duplicated(keep="first").to_numpy()
        if dup.any():
            X, row_ids = X[~dup], row_ids[~dup]
            labels = None if labels is None else labels[~dup]
            notes.append(f"{int(dup.sum())} duplicate row(s) removed (first occurrence kept).")
    n_dups = n0 - X.shape[0]

    if X.shape[1] < 2:
        raise ValidationError(f"Only {X.shape[1]} usable feature(s) remain after cleaning; at least 2 are required.", code="too_few_features")
    if X.shape[0] < MIN_SAMPLES.get(task, 3):
        raise ValidationError(f"Only {X.shape[0]} row(s) remain after cleaning; at least {MIN_SAMPLES.get(task, 3)} are required.", code="insufficient_samples")

    scaler = None
    if cfg.scaling == "standard":
        scaler = StandardScaler()
    elif cfg.scaling == "minmax":
        scaler = MinMaxScaler()
    Xs = X if scaler is None else scaler.fit_transform(X).astype(np.float32, copy=False)
    if not np.isfinite(Xs).all():
        raise ValidationError("Non-finite values appeared during scaling (extreme magnitudes?). Try scaling = none.", code="non_finite_after_scaling")

    info = {
        "scaling": cfg.scaling,
        "imputation": {"strategy": "median", "missing_values": n_missing, "features_with_missing": feats_missing,
                       "infinite_values_treated_as_missing": n_inf},
        "removed_features": removed[:50], "removed_features_total": len(removed),
        "duplicates_removed": int(n_dups), "drop_constant_features": bool(cfg.drop_constant and not ds.is_image),
        "shape_before": [n0, p0], "shape_after": [int(Xs.shape[0]), int(Xs.shape[1])], "dtype": str(Xs.dtype), "notes": notes,
    }
    return PreprocessResult(X=Xs, X_unscaled=X, row_ids=row_ids, labels=labels, feature_names=[str(n) for n in names], scaler=scaler, info=info)
