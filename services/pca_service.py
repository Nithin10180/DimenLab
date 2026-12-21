"""Principal Component Analysis laboratory (scikit-learn ``PCA``).

``run_pca`` is the high-level entry point used by the API;
``embed_pca`` is the reusable core used by the algorithm-comparison service.

Terminology the UI keeps distinct:

* **output dimensionality** - how many components PCA computed (e.g. 120);
* **visualisation dimensionality** - how many of the first components are drawn (2 or 3).
"""
from __future__ import annotations

import csv
import io
import time
from dataclasses import dataclass, asdict
from typing import Any, Iterator

import numpy as np
from sklearn.decomposition import PCA

from config import Config
from services import metrics
from services.interpretation import interpret_pca
from services.datasets import Dataset, dataset_header, default_scaling, load_dataset, points_payload, select_rows
from services.preprocessing import PreprocessConfig, PreprocessResult, preprocess
from services.reconstruction import FittedPCA, curve_ks, eigen_images, mse_curve
from utils.errors import ValidationError
from utils.serialization import round_list, safe_csv_cell, safe_filename
from utils.validators import SCALINGS, get_bool, get_choice, get_int, get_int_list

SOLVERS = ("auto", "full", "covariance_eigh", "arpack", "randomized")
MAX_LOADING_FEATURES = 60


@dataclass
class PCAParams:
    n_components: int
    sample_size: int
    scaling: str | None          # None -> dataset default
    seed: int
    svd_solver: str
    viz_dims: int
    classes: list[int] | None
    variance_targets: bool
    drop_duplicates: bool


def parse_pca_params(raw: dict, cfg: Config) -> PCAParams:
    scaling = raw.get("scaling")
    if scaling is not None:
        scaling = get_choice(raw, "scaling", "none", SCALINGS)
    return PCAParams(
        n_components=get_int(raw, "n_components", 120, 1, cfg.max_pca_components),
        sample_size=get_int(raw, "sample_size", min(1000, cfg.max_pca_samples), 3, cfg.max_pca_samples),
        scaling=scaling, seed=get_int(raw, "seed", 42, 0, 2**31 - 1),
        svd_solver=get_choice(raw, "svd_solver", "auto", SOLVERS), viz_dims=get_int(raw, "viz_dims", 2, 2, 3),
        classes=get_int_list(raw, "classes", 0, 99), variance_targets=get_bool(raw, "variance_targets", False),
        drop_duplicates=get_bool(raw, "drop_duplicates", False))


def check_components(n_samples: int, n_features: int, k: int, solver: str, viz_dims: int) -> None:
    """Validate n_components against the data shape, solver and the requested visualisation."""
    mx = min(n_samples, n_features)
    if k > mx:
        raise ValidationError(f"n_components={k} exceeds min(samples={n_samples}, features={n_features}) = {mx}. Lower it or use more samples.",
                              field="n_components", code="invalid_components")
    if solver == "arpack" and k >= mx:
        raise ValidationError(f"The 'arpack' solver needs n_components < min(samples, features) = {mx}; got {k}.", field="n_components", code="invalid_components")
    if k < viz_dims:
        raise ValidationError(f"A {viz_dims}D plot needs at least {viz_dims} components (got {k}).", field="n_components", code="invalid_components")


def _loading_payload(ds: Dataset, pca: PCA, pre: PreprocessResult, n: int = 10) -> dict | None:
    comps = pca.components_[: min(n, pca.n_components_)]
    if ds.is_image and comps.shape[1] == ds.n_features:
        return {"type": "images", "images": eigen_images(comps, ds.image_shape),
                "note": "Eigen-images: each component's weights per pixel, stretched to 0-255 for display (sign and scale are arbitrary)."}
    if comps.shape[1] <= MAX_LOADING_FEATURES:
        return {"type": "matrix", "components": [f"PC{i + 1}" for i in range(len(comps))], "features": pre.feature_names,
                "values": np.round(comps.astype(np.float64), 4).tolist()}
    return None


def _fit_pca_matrix(ds: Dataset, params: PCAParams) -> tuple[PreprocessResult, PCA, np.ndarray, str, str, int, float, list[str]]:
    """Shared deterministic preprocessing + PCA fit used by both ``run_pca`` and full-component CSV export."""
    idx = select_rows(ds, params.sample_size, params.seed, params.classes)
    sub = ds.subset(idx)
    scaling = params.scaling or default_scaling(ds)
    pre = preprocess(sub, PreprocessConfig(scaling=scaling, drop_duplicates=params.drop_duplicates, drop_constant=not ds.is_image), "pca")
    X = pre.X
    n, p = X.shape
    warnings: list[str] = []
    K = params.n_components
    check_components(n, p, K, params.svd_solver, params.viz_dims)

    solver = params.svd_solver
    k_fit = K
    if params.variance_targets:
        k_fit = min(n, p)                                   # need the whole spectrum to locate 90/95/99 %
        if solver in {"arpack", "randomized"}:
            warnings.append(f"SVD solver changed from '{solver}' to 'full': the variance-target search needs every component.")
            solver = "full"

    pca = PCA(n_components=k_fit, svd_solver=solver, random_state=params.seed)
    t_fit = time.perf_counter()
    try:
        Z = pca.fit_transform(X)
    except ValueError as exc:                               # solver-specific constraints raised by sklearn
        raise ValidationError(f"PCA could not run with these settings: {str(exc)[:200]}", field="svd_solver", code="invalid_components") from None
    fit_seconds = time.perf_counter() - t_fit
    # "auto" is resolved by scikit-learn (randomized for a few components of a large matrix, an exact solver otherwise).
    # Report what actually ran: randomized SVD is an approximation, so its explained variance / MSE differ slightly.
    solver_used = getattr(pca, "_fit_svd_solver", None) or solver
    return pre, pca, Z, scaling, solver_used, k_fit, fit_seconds, warnings


def run_pca(ds: Dataset, params: PCAParams, cfg: Config) -> tuple[dict[str, Any], list[str]]:
    t_total = time.perf_counter()
    pre, pca, Z, scaling, solver_used, k_fit, fit_seconds, warnings = _fit_pca_matrix(ds, params)
    X = pre.X
    n, p = X.shape
    K = params.n_components

    evr = pca.explained_variance_ratio_.astype(np.float64)
    cum = np.cumsum(evr)
    model = FittedPCA.from_sklearn(pca)

    # In-sample reconstruction with K components, measured in the UNSCALED space, unclipped.
    X_hat = pre.reverse_scaling(model.inverse_transform(Z[:, :K], K))
    mse_in = metrics.reconstruction_mse(pre.X_unscaled, X_hat)

    mse_held = None
    held_note = None
    if ds.id == "fashion_mnist" and not ds.is_custom:
        held = load_dataset("fashion_mnist", cfg, "heldout")
        Xh = held.X[: cfg.max_pca_samples]
        Xh_s = pre.scaler.transform(Xh).astype(np.float32) if pre.scaler is not None else Xh
        Xh_hat = pre.reverse_scaling(model.reconstruct(Xh_s, K))
        mse_held = metrics.reconstruction_mse(Xh, Xh_hat)
        held_note = f"Held-out MSE uses {len(Xh):,} official TEST-set images that were not used to fit this PCA."

    ks = [k for k in curve_ks(k_fit)]
    curve = mse_curve(model, X, pre.X_unscaled, ks, unscale=pre.reverse_scaling if pre.scaler is not None else None)

    targets = metrics.components_for_variance(cum) if params.variance_targets else None
    notes = [
        f"Output dimensionality = {K} components; the scatter plot shows the first {params.viz_dims} only.",
        "Feature reduction % counts features, not retained information - see explained variance.",
        "Reconstruction MSE is in-sample (PCA was fitted on the same rows) and measured in unscaled feature space without clipping.",
    ]
    if pre.scaler is not None:
        notes.append("Features were scaled before PCA, but reconstruction MSE is reported back in the original units. Columns with large numeric ranges therefore dominate it; "
                     "explained variance (computed on the scaled data) is the scale-free measure to compare across datasets.")
    if held_note:
        notes.append(held_note)
    if solver_used == "randomized":
        notes.append("The randomized SVD solver was used (scikit-learn's automatic choice for a few components of a large matrix). It is an approximation: "
                     "explained variance and reconstruction MSE can differ slightly from the exact solver. Choose 'full' for exact values.")

    result = {
        "algorithm": "pca", "mode": "live",
        "dataset": dataset_header(ds, n),
        "points": points_payload(pre.row_ids, pre.labels, Z[:, : params.viz_dims]),
        "label_names": ds.class_names,
        "dimensions": {"original": ds.n_features, "input_to_pca": p, "output": K, "visualization": params.viz_dims},
        "metrics": {
            "feature_reduction_pct": metrics.feature_reduction_pct(p, K),
            "total_explained_variance": float(cum[K - 1]),
            "reconstruction_mse": mse_in, "reconstruction_mse_scope": "in-sample",
            "reconstruction_mse_heldout": mse_held,
            "samples_processed": int(n),
        },
        "timing": {"fit_transform_seconds": fit_seconds, "total_seconds": time.perf_counter() - t_total},
        "variance": {
            "explained_variance_ratio": round_list(evr, 6), "cumulative": round_list(cum, 6), "eigenvalues": round_list(pca.explained_variance_, 6),
            "components_fitted": int(k_fit), "components_for_variance": targets,
            "target_note": "Smallest number of components whose cumulative explained variance reaches the target, for this sample." if targets else None,
        },
        "reconstruction_curve": {"k": ks, "mse": [float(v) for v in curve], "scope": "in-sample, unscaled space, unclipped"},
        "loadings": _loading_payload(ds, pca, pre),
        "preprocessing": pre.info,
        "params": {**asdict(params), "scaling": scaling, "svd_solver_requested": params.svd_solver, "svd_solver_used": solver_used},
        "notes": notes,
    }
    result["interpretation"] = interpret_pca(result)
    return result, warnings


def compute_full_pca_export(ds: Dataset, params: PCAParams, cfg: Config) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, list[str] | None, str]:
    """Compute the full ``(n, K)`` PCA coordinate matrix with a memory-safety cell cap."""
    n_pool = ds.n_rows
    if params.classes is not None and ds.y is not None:
        n_pool = int(np.sum(np.isin(ds.y, params.classes)))
    n_est = min(params.sample_size, n_pool)
    if n_est * params.n_components > cfg.max_pca_export_cells:
        raise ValidationError(
            f"Full PCA export would produce about {n_est * params.n_components:,} numeric cells, "
            f"exceeding the {cfg.max_pca_export_cells:,}-cell limit on the '{cfg.profile}' profile. "
            "Reduce sample size or n_components, or raise DIMENLAB_MAX_PCA_EXPORT_CELLS when self-hosting.",
            field="n_components",
            code="export_too_large",
        )
    pre, _pca, Z, _scaling, _solver_used, _k_fit, _fit_s, _warns = _fit_pca_matrix(ds, params)
    Z_k = np.ascontiguousarray(Z[:, : params.n_components], dtype=np.float32)
    if Z_k.shape[0] * Z_k.shape[1] > cfg.max_pca_export_cells:
        raise ValidationError(
            f"Full PCA export ({Z_k.shape[0]:,} × {Z_k.shape[1]:,} cells) exceeds the {cfg.max_pca_export_cells:,}-cell limit.",
            field="n_components",
            code="export_too_large",
        )
    filename = safe_filename(f"dimenlab_pca_{ds.id}_{params.n_components}pcs") + ".csv"
    return Z_k, pre.row_ids, pre.labels, ds.class_names, filename


def iter_full_pca_csv(Z_k: np.ndarray, row_ids: np.ndarray, labels: np.ndarray | None,
                      class_names: list[str] | None, chunk_rows: int = 64) -> Iterator[str]:
    """Stream a formula-injection-safe CSV of all K transformed PCA components."""
    n, k = Z_k.shape
    header = ["row_id"] + (["label", "label_name"] if labels is not None else []) + [f"PC{i + 1}" for i in range(k)]
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow([safe_csv_cell(col) for col in header])
    yield buf.getvalue()

    for start in range(0, n, chunk_rows):
        buf.seek(0)
        buf.truncate(0)
        end = min(start + chunk_rows, n)
        for i in range(start, end):
            row: list[Any] = [safe_csv_cell(str(row_ids[i]))]
            if labels is not None:
                lab = int(labels[i])
                name = class_names[lab] if isinstance(class_names, list) and 0 <= lab < len(class_names) else str(lab)
                row += [lab, safe_csv_cell(name)]
            for val in Z_k[i]:
                f = float(val)
                row.append(safe_csv_cell(float(f"{f:.6g}")) if np.isfinite(f) else "")
            writer.writerow(row)
        yield buf.getvalue()


def embed_pca(pre: PreprocessResult, n_components: int, seed: int) -> dict[str, Any]:
    """Core used by the comparison service: PCA with ``n_components`` on an already-preprocessed matrix."""
    X = pre.X
    t0 = time.perf_counter()
    pca = PCA(n_components=n_components, svd_solver="auto", random_state=seed)
    Z = pca.fit_transform(X)
    seconds = time.perf_counter() - t0
    model = FittedPCA.from_sklearn(pca)
    mse = metrics.reconstruction_mse(pre.X_unscaled, pre.reverse_scaling(model.inverse_transform(Z, n_components)))
    return {"Z": Z, "seconds": seconds,
            "explained_variance": float(pca.explained_variance_ratio_.sum()), "reconstruction_mse": mse,
            "params": {"n_components": n_components, "svd_solver": "auto", "random_state": seed}}
