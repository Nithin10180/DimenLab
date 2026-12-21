"""t-SNE laboratory (scikit-learn ``TSNE``).

Parameter names target the PINNED scikit-learn (see requirements.txt):
``max_iter`` (renamed from ``n_iter`` in 1.5; ``n_iter`` was removed later) and
``learning_rate="auto"``. ``tests/test_reduction_api.py`` asserts ``max_iter`` exists so a
dependency bump that breaks the API fails CI instead of production.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, asdict
from typing import Any

import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from config import MIN_TSNE_ITER, Config
from services import metrics
from services.interpretation import interpret_tsne
from services.datasets import Dataset, dataset_header, default_scaling, points_payload, select_rows
from services.preprocessing import PreprocessConfig, PreprocessResult, preprocess
from utils.errors import ValidationError
from utils.validators import SCALINGS, get_bool, get_choice, get_float, get_int, get_int_list

INITS = ("pca", "random")

NOT_APPLICABLE = {
    "explained_variance": "t-SNE has no eigen-decomposition, so there is no PCA-style explained variance.",
    "reconstruction_mse": "scikit-learn's TSNE has no inverse_transform, so no reconstruction error can be computed.",
    "classification_accuracy": "t-SNE is an unsupervised visualisation method, not a classifier.",
}
LIMITATIONS = [
    "t-SNE emphasises local neighbourhoods: points that are close in the plot were probably close in the original space.",
    "Distances BETWEEN clusters and the SIZES of clusters are not reliable - do not read them as real separations or densities.",
    "t-SNE does not provide PCA-style explained variance.",
    "scikit-learn's TSNE has no inverse_transform and no out-of-sample transform: new points cannot be projected into an existing map.",
    "t-SNE is a visualisation method, not a classification model.",
]


@dataclass
class TSNEParams:
    sample_size: int
    perplexity: float
    learning_rate: float | str
    max_iter: int
    seed: int
    init: str
    pca_preprocess: bool
    pca_components: int
    n_components: int
    scaling: str | None
    classes: list[int] | None
    drop_duplicates: bool



def _finite_or_none(value: float) -> float | None:
    """scikit-learn leaves kl_divergence_ at the float maximum when the optimiser never ran; never report that as a result."""
    v = float(value)
    return v if np.isfinite(v) and v < 1e300 else None

def parse_tsne_params(raw: dict, cfg: Config) -> TSNEParams:
    lr = raw.get("learning_rate", "auto")
    if isinstance(lr, str) and lr.strip().lower() == "auto":
        lr = "auto"
    else:
        lr = get_float({"learning_rate": lr}, "learning_rate", 200.0, 10.0, 1000.0)
    scaling = raw.get("scaling")
    if scaling is not None:
        scaling = get_choice(raw, "scaling", "none", SCALINGS)
    return TSNEParams(
        sample_size=get_int(raw, "sample_size", min(300, cfg.max_tsne_samples), 10, cfg.max_tsne_samples),
        perplexity=get_float(raw, "perplexity", 30.0, 1.0, 1000.0), learning_rate=lr,
        max_iter=get_int(raw, "max_iter", cfg.default_tsne_iter, MIN_TSNE_ITER, cfg.max_tsne_iter),
        seed=get_int(raw, "seed", 42, 0, 2**31 - 1), init=get_choice(raw, "init", "pca", INITS),
        pca_preprocess=get_bool(raw, "pca_preprocess", True), pca_components=get_int(raw, "pca_components", 50, 2, 200),
        n_components=get_int(raw, "n_components", 2, 2, 3), scaling=scaling, classes=get_int_list(raw, "classes", 0, 99),
        drop_duplicates=get_bool(raw, "drop_duplicates", False))


def check_perplexity(perplexity: float, n_samples: int) -> list[str]:
    if perplexity >= n_samples:
        raise ValidationError(f"perplexity ({perplexity:g}) must be smaller than the number of samples ({n_samples}).",
                              field="perplexity", code="invalid_perplexity")
    if perplexity < 1:
        raise ValidationError("perplexity must be at least 1.", field="perplexity", code="invalid_perplexity")
    if perplexity > (n_samples - 1) / 3:
        return [f"perplexity {perplexity:g} is large relative to {n_samples} samples; values around 5-50 and below n/3 usually work best."]
    return []


def embed_tsne(pre: PreprocessResult, p: TSNEParams, cpu_threads: int = 1) -> tuple[dict[str, Any], list[str]]:
    """Optional PCA pre-reduction followed by t-SNE, on an already-preprocessed matrix."""
    X = pre.X
    n, n_feat = X.shape
    warnings = check_perplexity(p.perplexity, n)
    X_in, pca_info = X, None
    if p.pca_preprocess:
        k_pre = min(p.pca_components, n - 1, n_feat)
        if n_feat <= p.pca_components:
            warnings.append(f"PCA pre-reduction skipped: the data already has only {n_feat} feature(s) (<= {p.pca_components}).")
        else:
            t0 = time.perf_counter()
            pca = PCA(n_components=k_pre, svd_solver="auto", random_state=p.seed)
            X_in = pca.fit_transform(X)
            pca_info = {"components_used": int(k_pre), "components_requested": p.pca_components, "variance_retained": float(pca.explained_variance_ratio_.sum()),
                        "seconds": time.perf_counter() - t0}
    t0 = time.perf_counter()
    tsne = TSNE(n_components=p.n_components, perplexity=p.perplexity, learning_rate=p.learning_rate, max_iter=p.max_iter,
                init=p.init, random_state=p.seed, method="barnes_hut", n_jobs=max(1, cpu_threads))
    try:
        Z = tsne.fit_transform(X_in)
    except ValueError as exc:
        raise ValidationError(f"t-SNE could not run with these settings: {str(exc)[:200]}", code="invalid_parameters") from None
    seconds = time.perf_counter() - t0
    trust, k_used = metrics.trustworthiness_score(X, Z, 5)           # vs the preprocessed FULL-dimensional features
    return {"Z": Z, "seconds": seconds, "kl_divergence": _finite_or_none(tsne.kl_divergence_), "n_iter": int(tsne.n_iter_),
            "trustworthiness": trust, "trustworthiness_k": k_used, "pca_preprocessing": pca_info, "input_dim": int(X_in.shape[1]),
            "params": {"perplexity": p.perplexity, "learning_rate": p.learning_rate, "max_iter": p.max_iter, "init": p.init,
                       "random_state": p.seed, "n_components": p.n_components, "method": "barnes_hut"}}, warnings


def run_tsne(ds: Dataset, params: TSNEParams, cfg: Config) -> tuple[dict[str, Any], list[str]]:
    t_total = time.perf_counter()
    idx = select_rows(ds, params.sample_size, params.seed, params.classes)
    sub = ds.subset(idx)
    scaling = params.scaling or default_scaling(ds)
    pre = preprocess(sub, PreprocessConfig(scaling=scaling, drop_duplicates=params.drop_duplicates, drop_constant=not ds.is_image), "tsne")
    if params.n_components > pre.X.shape[1]:
        raise ValidationError(f"A {params.n_components}D embedding needs at least {params.n_components} features.", field="n_components", code="invalid_components")
    res, warnings = embed_tsne(pre, params, cfg.cpu_threads)
    n = pre.X.shape[0]
    data = {
        "algorithm": "tsne", "mode": "live", "dataset": dataset_header(ds, n),
        "points": points_payload(pre.row_ids, pre.labels, res["Z"]), "label_names": ds.class_names,
        "dimensions": {"original": ds.n_features, "input_to_tsne": res["input_dim"], "output": params.n_components, "visualization": params.n_components},
        "metrics": {"kl_divergence": res["kl_divergence"], "trustworthiness": res["trustworthiness"], "trustworthiness_k": res["trustworthiness_k"],
                    "iterations_run": res["n_iter"], "samples_processed": int(n)},
        "metric_notes": {"trustworthiness": "Neighbourhood preservation in [0, 1] vs the preprocessed full-dimensional features (k=%s). Not accuracy." % res["trustworthiness_k"],
                         "kl_divergence": "t-SNE's own objective. Only comparable between runs on the same data with the same perplexity."},
        "timing": {"fit_transform_seconds": res["seconds"], "total_seconds": time.perf_counter() - t_total},
        "preprocessing": pre.info, "pca_preprocessing": res["pca_preprocessing"],
        "params": {**asdict(params), "scaling": scaling}, "not_applicable": NOT_APPLICABLE, "notes": LIMITATIONS,
    }
    data["interpretation"] = interpret_tsne(data)
    return data, warnings
