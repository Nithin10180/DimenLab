"""Side-by-side comparison of PCA, t-SNE and (optionally) UMAP.

Fairness rules enforced here:

* ONE sample selection and ONE preprocessing run feed every method, so all
  methods see identical rows (same ids/labels) and identical features.
* Every method outputs the same number of dimensions.
* Metrics are reported only where they apply; everything else is ``None``
  (shown as N/A). Objectives are never presented as one common score.
* No method is declared "best": the response carries metric definitions and
  per-method strengths/limitations so the reader can judge for their purpose.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from config import MIN_TSNE_ITER, Config
from services import metrics, umap_service
from services.interpretation import interpret_comparison
from services.datasets import Dataset, dataset_header, default_scaling, points_payload, select_rows
from services.pca_service import embed_pca
from services.preprocessing import PreprocessConfig, preprocess
from services.tsne_service import TSNEParams, check_perplexity, embed_tsne
from services.umap_service import UMAPParams, embed_umap
from utils.errors import OptionalDependencyError, ValidationError
from utils.validators import SCALINGS, get_choice, get_float, get_int, get_int_list

METHODS = ("pca", "tsne", "umap")

STRENGTHS = {
    "pca": {"strengths": ["Fast, deterministic and linear.", "Has an inverse (reconstruction) and explained variance.", "Components are interpretable as weighted feature combinations.", "Can project new points."],
            "limitations": ["Only captures linear structure.", "2-3 components often miss most variance of high-dimensional data.", "Sensitive to feature scaling."]},
    "tsne": {"strengths": ["Reveals local neighbourhood / cluster structure very well.", "Handles non-linear manifolds."],
             "limitations": ["Slow (roughly quadratic-ish in n for exact methods; Barnes-Hut is n log n).", "Cluster sizes and between-cluster distances are not meaningful.", "No inverse_transform or out-of-sample transform in scikit-learn.", "Results depend on perplexity, initialisation and seed."]},
    "umap": {"strengths": ["Often faster than t-SNE on larger data.", "Tends to keep more global structure than t-SNE.", "Can embed new points."],
             "limitations": ["Optional dependency (Numba).", "Sensitive to n_neighbors / min_dist.", "Distances in the plot are not literal."]},
}
METRIC_DEFINITIONS = {
    "trustworthiness": "Neighbourhood preservation in [0, 1] (k=5) against the preprocessed high-dimensional features. Applies to every method; higher = local neighbourhoods better preserved. Not accuracy.",
    "silhouette_labels": "Silhouette computed in the EMBEDDING using the dataset's KNOWN class labels (not a clustering result). It measures how separated known classes look in the picture. It is NOT classification accuracy and is not comparable across datasets.",
    "explained_variance": "PCA only: share of total variance captured by the first d components.",
    "reconstruction_mse": "PCA only: in-sample MSE of the d-component reconstruction in unscaled feature space, unclipped.",
    "kl_divergence": "t-SNE only: its own optimisation objective. It cannot be compared with any other method's score.",
    "runtime_seconds": "Wall-clock seconds of the algorithm's fit step on this server for this sample (excludes preprocessing).",
}


@dataclass
class CompareParams:
    sample_size: int
    scaling: str | None
    seed: int
    n_components: int
    methods: list[str]
    classes: list[int] | None
    perplexity: float
    tsne_iter: int
    n_neighbors: int
    min_dist: float


def parse_compare_params(raw: dict, cfg: Config) -> CompareParams:
    methods = raw.get("methods", ["pca", "tsne"])
    if not isinstance(methods, list) or not methods or any(m not in METHODS for m in methods):
        raise ValidationError(f"'methods' must be a non-empty list drawn from: {', '.join(METHODS)}.", field="methods", code="invalid_choice")
    methods = [m for m in METHODS if m in set(methods)]
    scaling = raw.get("scaling")
    if scaling is not None:
        scaling = get_choice(raw, "scaling", "none", SCALINGS)
    return CompareParams(
        sample_size=get_int(raw, "sample_size", min(300, cfg.max_compare_samples), 30, cfg.max_compare_samples), scaling=scaling,
        seed=get_int(raw, "seed", 42, 0, 2**31 - 1), n_components=get_int(raw, "n_components", 2, 2, 3), methods=methods,
        classes=get_int_list(raw, "classes", 0, 99), perplexity=get_float(raw, "perplexity", 30.0, 1.0, 1000.0),
        tsne_iter=get_int(raw, "tsne_iter", min(500, cfg.max_tsne_iter), MIN_TSNE_ITER, cfg.max_tsne_iter),
        n_neighbors=get_int(raw, "n_neighbors", 15, 2, 200), min_dist=get_float(raw, "min_dist", 0.1, 0.0, 1.0))


def run_comparison(ds: Dataset, params: CompareParams, cfg: Config) -> tuple[dict[str, Any], list[str]]:
    if "umap" in params.methods and not umap_service.is_available():
        raise OptionalDependencyError(umap_service.INSTALL_HINT + " Or remove UMAP from the selected methods.", code="umap_not_installed")
    t_total = time.perf_counter()
    idx = select_rows(ds, params.sample_size, params.seed, params.classes)
    scaling = params.scaling or default_scaling(ds)
    pre = preprocess(ds.subset(idx), PreprocessConfig(scaling=scaling, drop_constant=not ds.is_image), "compare")
    n, p = pre.X.shape
    if params.n_components > p:
        raise ValidationError(f"A {params.n_components}D embedding needs at least {params.n_components} features.", field="n_components", code="invalid_components")
    warnings: list[str] = []
    if "tsne" in params.methods:
        warnings += check_perplexity(params.perplexity, n)

    results: dict[str, Any] = {}
    for method in params.methods:
        if method == "pca":
            r = embed_pca(pre, params.n_components, params.seed)
            extra = {"explained_variance": r["explained_variance"], "reconstruction_mse": r["reconstruction_mse"], "kl_divergence": None}
            algo_params, z = r["params"], r["Z"]
        elif method == "tsne":
            tp = TSNEParams(sample_size=n, perplexity=params.perplexity, learning_rate="auto", max_iter=params.tsne_iter, seed=params.seed, init="pca",
                            pca_preprocess=True, pca_components=50, n_components=params.n_components, scaling=scaling, classes=params.classes, drop_duplicates=False)
            r, w = embed_tsne(pre, tp, cfg.cpu_threads)
            warnings += w
            extra = {"explained_variance": None, "reconstruction_mse": None, "kl_divergence": r["kl_divergence"]}
            algo_params, z = r["params"], r["Z"]
        else:
            up = UMAPParams(sample_size=n, n_neighbors=params.n_neighbors, min_dist=params.min_dist, metric="euclidean", n_components=params.n_components,
                            seed=params.seed, scaling=scaling, classes=params.classes)
            r = embed_umap(pre, up)
            extra = {"explained_variance": None, "reconstruction_mse": None, "kl_divergence": None}
            algo_params, z = r["params"], r["Z"]
        trust = r.get("trustworthiness") if method != "pca" else metrics.trustworthiness_score(pre.X, z, 5)[0]
        k_used = metrics.trustworthiness_score(pre.X, z, 5)[1] if method == "pca" else r.get("trustworthiness_k")
        results[method] = {
            "coords": {"x": np.round(z[:, 0], 4).tolist(), "y": np.round(z[:, 1], 4).tolist(), "z": np.round(z[:, 2], 4).tolist() if z.shape[1] > 2 else None},
            "runtime_seconds": r["seconds"], "input_dim": p, "output_dim": params.n_components, "params": algo_params,
            "metrics": {"trustworthiness": trust, "trustworthiness_k": k_used, "silhouette_labels": metrics.silhouette_by_labels(z, pre.labels), **extra},
            **STRENGTHS[method]}

    base = points_payload(pre.row_ids, pre.labels, np.zeros((n, 2)))
    result = {
        "algorithm": "comparison", "mode": "live", "dataset": dataset_header(ds, n),
        "shared": {"ids": base["ids"], "labels": base["labels"], "samples": int(n), "input_features": int(p), "output_dimensions": params.n_components,
                   "scaling": scaling, "seed": params.seed},
        "label_names": ds.class_names, "methods": results, "method_order": params.methods,
        "metric_definitions": METRIC_DEFINITIONS, "preprocessing": pre.info,
        "timing": {"total_seconds": time.perf_counter() - t_total},
        "notes": ["All methods use the identical sample, preprocessing, seed and output dimensionality.",
                  "N/A means the metric is not defined for that method. No overall winner is declared: the right method depends on whether you need speed, reconstruction, local structure or the ability to project new data."],
    }
    result["interpretation"] = interpret_comparison(result)
    return result, warnings
