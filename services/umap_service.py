"""Optional UMAP laboratory.

``umap-learn`` (which pulls in Numba) is an OPTIONAL dependency listed in
``requirements-optional.txt``. It is imported lazily so the core application
starts, runs and passes its tests without it.
"""
from __future__ import annotations

import importlib
import inspect
import time
from dataclasses import dataclass, asdict
from typing import Any

import numpy as np

from config import Config
from services import metrics
from services.interpretation import interpret_umap
from services.datasets import Dataset, dataset_header, default_scaling, points_payload, select_rows
from services.preprocessing import PreprocessConfig, PreprocessResult, preprocess
from utils.errors import OptionalDependencyError, ValidationError
from utils.validators import SCALINGS, get_choice, get_float, get_int, get_int_list

METRICS = ("euclidean", "manhattan", "cosine", "correlation", "chebyshev")
INSTALL_HINT = "UMAP is optional and not installed on this server. To enable it locally run: pip install -r requirements-optional.txt"


def is_available() -> bool:
    try:
        importlib.import_module("umap")
        return True
    except Exception:  # ImportError, or numba failing to initialise
        return False


def _umap_class():
    try:
        return importlib.import_module("umap").UMAP
    except Exception:
        raise OptionalDependencyError(INSTALL_HINT, code="umap_not_installed") from None


@dataclass
class UMAPParams:
    sample_size: int
    n_neighbors: int
    min_dist: float
    metric: str
    n_components: int
    seed: int
    scaling: str | None
    classes: list[int] | None


def parse_umap_params(raw: dict, cfg: Config) -> UMAPParams:
    scaling = raw.get("scaling")
    if scaling is not None:
        scaling = get_choice(raw, "scaling", "none", SCALINGS)
    return UMAPParams(
        sample_size=get_int(raw, "sample_size", min(500, cfg.max_umap_samples), 10, cfg.max_umap_samples),
        n_neighbors=get_int(raw, "n_neighbors", 15, 2, 200), min_dist=get_float(raw, "min_dist", 0.1, 0.0, 1.0),
        metric=get_choice(raw, "metric", "euclidean", METRICS), n_components=get_int(raw, "n_components", 2, 2, 3),
        seed=get_int(raw, "seed", 42, 0, 2**31 - 1), scaling=scaling, classes=get_int_list(raw, "classes", 0, 99))


def embed_umap(pre: PreprocessResult, p: UMAPParams) -> dict[str, Any]:
    UMAP = _umap_class()
    n = pre.X.shape[0]
    if p.n_neighbors >= n:
        raise ValidationError(f"n_neighbors ({p.n_neighbors}) must be smaller than the number of samples ({n}).", field="n_neighbors", code="invalid_neighbors")
    t0 = time.perf_counter()
    # random_state makes UMAP single-threaded but reproducible; low_memory keeps RAM small.
    options: dict[str, Any] = {"n_neighbors": p.n_neighbors, "min_dist": p.min_dist, "metric": p.metric, "n_components": p.n_components,
                               "random_state": p.seed, "low_memory": True, "n_jobs": 1}
    # umap-learn 0.6 announces that its default layout pipeline will change (and "produce different embeddings").
    # Pin the pipeline this project was tested with so results stay stable across upgrades; older versions lack the option.
    if "compatibility_layout" in inspect.signature(UMAP).parameters:
        options["compatibility_layout"] = True
    reducer = UMAP(**options)
    try:
        Z = reducer.fit_transform(pre.X)
    except (ValueError, TypeError) as exc:
        raise ValidationError(f"UMAP could not run with these settings: {str(exc)[:200]}", code="invalid_parameters") from None
    seconds = time.perf_counter() - t0
    trust, k = metrics.trustworthiness_score(pre.X, Z, 5)
    return {"Z": np.asarray(Z), "seconds": seconds, "trustworthiness": trust, "trustworthiness_k": k,
            "params": {"n_neighbors": p.n_neighbors, "min_dist": p.min_dist, "metric": p.metric, "n_components": p.n_components, "random_state": p.seed,
                       **({"compatibility_layout": True} if "compatibility_layout" in options else {})}}


def run_umap(ds: Dataset, params: UMAPParams, cfg: Config) -> tuple[dict[str, Any], list[str]]:
    _umap_class()                                           # fail fast with the install hint
    t_total = time.perf_counter()
    idx = select_rows(ds, params.sample_size, params.seed, params.classes)
    sub = ds.subset(idx)
    scaling = params.scaling or default_scaling(ds)
    pre = preprocess(sub, PreprocessConfig(scaling=scaling, drop_constant=not ds.is_image), "umap")
    if params.n_components > pre.X.shape[1]:
        raise ValidationError(f"A {params.n_components}D embedding needs at least {params.n_components} features.", field="n_components", code="invalid_components")
    res = embed_umap(pre, params)
    n = pre.X.shape[0]
    result = {
        "algorithm": "umap", "mode": "live", "dataset": dataset_header(ds, n),
        "points": points_payload(pre.row_ids, pre.labels, res["Z"]), "label_names": ds.class_names,
        "dimensions": {"original": ds.n_features, "input_to_umap": int(pre.X.shape[1]), "output": params.n_components, "visualization": params.n_components},
        "metrics": {"trustworthiness": res["trustworthiness"], "trustworthiness_k": res["trustworthiness_k"], "samples_processed": int(n)},
        "metric_notes": {"trustworthiness": "Neighbourhood preservation in [0, 1] vs the preprocessed full-dimensional features. Not accuracy."},
        "timing": {"fit_transform_seconds": res["seconds"], "total_seconds": time.perf_counter() - t_total},
        "preprocessing": pre.info, "params": {**asdict(params), "scaling": scaling, **({"compatibility_layout": True} if res["params"].get("compatibility_layout") else {})},
        "not_applicable": {"explained_variance": "UMAP has no variance decomposition.", "reconstruction_mse": "umap-learn's inverse_transform is approximate and is not evaluated here.",
                           "classification_accuracy": "UMAP is unsupervised here; accuracy is not an evaluation metric."},
        "notes": ["UMAP preserves more global structure than t-SNE in many cases, but distances in the embedding are still not literal.",
                  "Embeddings depend on n_neighbors and min_dist; compare several settings before drawing conclusions."],
    }
    result["interpretation"] = interpret_umap(result)
    return result, []
