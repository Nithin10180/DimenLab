"""PCA reconstruction: the portable model class, MSE curves and the image lab.

Why a ``FittedPCA`` class instead of calling sklearn at request time?
---------------------------------------------------------------------
The reconstruction lab fits ONE PCA model with the maximum number of
components *offline* (``scripts/precompute_demos.py``, scikit-learn
``PCA(svd_solver="full")``) and reuses prefixes of its components for every
slider position. Re-fitting on a 0.1-CPU free web service would take far too
long, so the fitted arrays are shipped as ``data/precomputed/fashion_pca_model.npz``.

``FittedPCA.transform`` / ``inverse_transform`` implement exactly the equations
used by ``sklearn.decomposition.PCA`` (``whiten=False``)::

    Z   = (X - mean) @ V[:k].T          # transform
    X^  = Z @ V[:k] + mean              # inverse_transform

``tests/test_numerics.py`` asserts numerical equality with sklearn's own
``transform`` / ``inverse_transform``.
"""
from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

from config import Config
from services import metrics
from services.datasets import FASHION_CLASS_NAMES, load_fashion_arrays
from utils.errors import NotFoundError, ValidationError
from utils.image_utils import colormap_error, normalize_to_uint8, png_data_uri, to_uint8_display

IMAGE_SCALE = 8                                  # 28 px -> 224 px PNGs (nearest neighbour)
QUICK_PICKS = (2, 5, 10, 25, 50, 100, 120, 200)


class FittedPCA:
    """Minimal, array-only PCA model with sklearn-equivalent transform/inverse_transform."""

    def __init__(self, components: np.ndarray, mean: np.ndarray, explained_variance: np.ndarray,
                 explained_variance_ratio: np.ndarray) -> None:
        self.components = np.ascontiguousarray(components, dtype=np.float32)        # (K, p), rows orthonormal
        self.mean = np.asarray(mean, dtype=np.float32)
        self.explained_variance = np.asarray(explained_variance, dtype=np.float64)
        self.explained_variance_ratio = np.asarray(explained_variance_ratio, dtype=np.float64)

    @classmethod
    def from_sklearn(cls, pca) -> "FittedPCA":
        return cls(pca.components_, pca.mean_, pca.explained_variance_, pca.explained_variance_ratio_)

    @property
    def n_components(self) -> int:
        return int(self.components.shape[0])

    @property
    def n_features(self) -> int:
        return int(self.components.shape[1])

    def _k(self, k: int | None) -> int:
        k = self.n_components if k is None else int(k)
        if not 1 <= k <= self.n_components:
            raise ValueError(f"k must be in 1..{self.n_components}")
        return k

    def transform(self, X: np.ndarray, k: int | None = None) -> np.ndarray:
        k = self._k(k)
        return (np.asarray(X, dtype=np.float32) - self.mean) @ self.components[:k].T

    def inverse_transform(self, Z: np.ndarray, k: int | None = None) -> np.ndarray:
        k = self._k(k)
        return np.asarray(Z, dtype=np.float32)[:, :k] @ self.components[:k] + self.mean

    def reconstruct(self, X: np.ndarray, k: int) -> np.ndarray:
        return self.inverse_transform(self.transform(X, k), k)


def fit_reference_model(X: np.ndarray, max_components: int, seed: int = 0) -> FittedPCA:
    """Fit sklearn PCA (exact LAPACK SVD) and wrap it. Used by the offline precompute script and tests."""
    from sklearn.decomposition import PCA

    pca = PCA(n_components=max_components, svd_solver="full", random_state=seed)
    pca.fit(X)
    return FittedPCA.from_sklearn(pca)


def mse_curve(model: FittedPCA, X_scaled: np.ndarray, X_original: np.ndarray, ks: Sequence[int],
              unscale: Callable[[np.ndarray], np.ndarray] | None = None) -> list[float]:
    """Reconstruction MSE for several k at the cost of ONE full reconstruction.

    Components are added incrementally (``rec_k = rec_{k_prev} + Z[:, prev:k] @ V[prev:k]``).
    MSE is measured against ``X_original`` after reversing any scaling, and the
    reconstruction is never clipped.
    """
    ks = sorted(set(int(k) for k in ks))
    Z = model.transform(X_scaled)                       # all components once
    acc = np.zeros_like(Z[:, :1] @ model.components[:1])  # (n, p) zeros, float32
    prev, out = 0, []
    for k in ks:
        acc += Z[:, prev:k] @ model.components[prev:k]
        prev = k
        rec = acc + model.mean
        if unscale is not None:
            rec = unscale(rec)
        out.append(metrics.reconstruction_mse(X_original, rec))
    return out


def curve_ks(max_k: int) -> list[int]:
    base = [1, 2, 3, 5, 8, 10, 15, 20, 25, 30, 40, 50, 65, 80, 100, 120, 150, 200, 300, 400, 600, 784]
    ks = [k for k in base if k <= max_k]
    if max_k not in ks:
        ks.append(max_k)
    return ks


# ------------------------------------------------------------------ Fashion lab
_MODEL_LOCK = threading.Lock()
_MODEL_CACHE: dict = {}


@dataclass
class FashionModel:
    pca: FittedPCA
    mse_fit: np.ndarray            # (K,) in-sample dataset MSE for k = 1..K
    mse_heldout: np.ndarray        # (K,) held-out dataset MSE for k = 1..K
    meta: dict


def load_fashion_model(cfg: Config) -> FashionModel:
    path = cfg.precomputed_dir / "fashion_pca_model.npz"
    key = str(path)
    with _MODEL_LOCK:
        if key in _MODEL_CACHE:
            return _MODEL_CACHE[key]
        if not path.exists():
            raise NotFoundError("The precomputed PCA model is missing. Run: python scripts/precompute_demos.py", code="demo_unavailable")
        with np.load(path, allow_pickle=False) as z:
            model = FashionModel(
                pca=FittedPCA(z["components"], z["mean"], z["explained_variance"], z["explained_variance_ratio"]),
                mse_fit=z["mse_fit"].astype(np.float64), mse_heldout=z["mse_heldout"].astype(np.float64),
                meta=json.loads(str(z["meta"])))
        _MODEL_CACHE[key] = model
        return model


def _class_index(arrays: dict, split_code: int, cls: int | None) -> np.ndarray:
    mask = arrays["split"] == split_code
    if cls is not None:
        mask &= arrays["y"] == cls
    return np.flatnonzero(mask)


def lab_overview(cfg: Config) -> dict:
    """Static description of the reconstruction lab (used by GET /api/demo/fashion_reconstruction)."""
    model = load_fashion_model(cfg)
    arrays = load_fashion_arrays(cfg.fashion_sample_path)
    K = model.pca.n_components
    counts = {name: [int(np.sum((arrays["split"] == code) & (arrays["y"] == c))) for c in range(10)]
              for name, code in (("fit", 0), ("heldout", 1))}
    return {
        "max_components": K, "quick_picks": [k for k in QUICK_PICKS if k <= K], "class_names": FASHION_CLASS_NAMES,
        "class_counts": counts, "k": list(range(1, K + 1)),
        "mse_fit": model.mse_fit.round(8).tolist(), "mse_heldout": model.mse_heldout.round(8).tolist(),
        "cumulative_explained_variance": np.cumsum(model.pca.explained_variance_ratio).round(6).tolist(),
        "model": model.meta, "mode": "precomputed",
        "splits": {"fit": "In-sample: official TRAINING-set images that PCA was fitted on.",
                   "heldout": "Held-out: official TEST-set images never used to fit PCA."},
    }


def reconstruct_image(cfg: Config, *, split: str, cls: int | None, index: int, k: int, gallery_ks: Sequence[int] | None = None) -> dict:
    """Reconstruct one image using the first ``k`` components of the shared model."""
    if split not in {"fit", "heldout"}:
        raise ValidationError("split must be 'fit' or 'heldout'.", field="split", code="invalid_choice")
    model = load_fashion_model(cfg)
    K = model.pca.n_components
    if not 1 <= k <= K:
        raise ValidationError(f"n_components must be between 1 and {K}.", field="n_components", code="out_of_range")
    if cls is not None and not 0 <= cls <= 9:
        raise ValidationError("class must be 0-9.", field="class", code="out_of_range")
    arrays = load_fashion_arrays(cfg.fashion_sample_path)
    pool = _class_index(arrays, 0 if split == "fit" else 1, cls)
    if len(pool) == 0:
        raise ValidationError("No images match this split/class.", code="empty_selection")
    pos = int(pool[index % len(pool)])                           # wrap-around makes Previous/Next safe
    shown_index = int(index % len(pool))

    x = (arrays["X"][pos].astype(np.float32) / 255.0)[None, :]   # normalised pixel space (0-1)
    z = model.pca.transform(x, k)                                # sklearn-equivalent PCA transform
    x_hat = model.pca.inverse_transform(z, k)                    # sklearn-equivalent inverse_transform (UNCLIPPED)
    err = np.abs(x - x_hat)[0]
    image_mse = metrics.reconstruction_mse(x, x_hat)             # computed on unclipped values
    clipped = int(np.sum((x_hat < 0) | (x_hat > 1)))             # display-only clipping, reported for transparency
    err_max = max(float(err.max()), 1e-6)

    gallery = None
    if gallery_ks:                                               # same image at several k (progressive reconstruction strip)
        z_all = model.pca.transform(x)
        gallery = []
        for gk in sorted({int(v) for v in gallery_ks if 1 <= int(v) <= K}):
            g_hat = model.pca.inverse_transform(z_all, gk)
            gallery.append({"k": gk, "image": png_data_uri(to_uint8_display(g_hat[0].reshape(28, 28)), 4),
                            "image_mse": metrics.reconstruction_mse(x, g_hat)})

    src_split = "train" if arrays["split"][pos] == 0 else "test"
    label = int(arrays["y"][pos])
    cumulative = float(np.cumsum(model.pca.explained_variance_ratio)[k - 1])
    return {
        "dataset": "fashion_mnist", "split": split,
        "split_label": "In-sample (training-set images used to fit PCA)" if split == "fit" else "Held-out (test-set images not used to fit PCA)",
        "class": cls, "class_name": None if cls is None else FASHION_CLASS_NAMES[cls],
        "index": shown_index, "count": int(len(pool)),
        "row_id": f"{src_split}-{int(arrays['source_index'][pos])}", "label": label, "label_name": FASHION_CLASS_NAMES[label],
        "n_components": k, "mode": "precomputed-model", "gallery": gallery,
        "images": {
            "original": png_data_uri(to_uint8_display(x[0].reshape(28, 28)), IMAGE_SCALE),
            "reconstruction": png_data_uri(to_uint8_display(x_hat[0].reshape(28, 28)), IMAGE_SCALE),   # clip for DISPLAY only
            "error": png_data_uri(colormap_error((err / err_max).reshape(28, 28)), IMAGE_SCALE),
        },
        "metrics": {
            "image_mse": image_mse,
            "dataset_mse_fit": float(model.mse_fit[k - 1]), "dataset_mse_heldout": float(model.mse_heldout[k - 1]),
            "explained_variance": cumulative, "feature_reduction_pct": metrics.feature_reduction_pct(784, k),
            "error_display_max": err_max, "pixels_clipped_for_display": clipped,
        },
        "metric_definition": ("MSE = mean over the 784 pixels of (x - x_hat)^2 in normalised 0-1 pixel space. x_hat is NOT clipped when "
                              "computing MSE; clipping to 0-1 is applied only to the displayed image. The error image is scaled to its own maximum."),
        "model": {"max_components": K, "fit_samples": model.meta.get("fit_samples"), "heldout_samples": model.meta.get("heldout_samples"),
                  "source": "Precomputed: one sklearn PCA fitted offline; prefixes of its components are reused for every k."},
    }


def eigen_images(components: np.ndarray, shape: tuple[int, int], n: int = 10) -> list[str]:
    scale = 4 if shape[0] >= 20 else 12
    return [png_data_uri(normalize_to_uint8(components[i].reshape(shape)), scale) for i in range(min(n, len(components)))]
