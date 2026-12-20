"""Built-in dataset registry, lazy loaders, CSV dataset builder and summaries.

Design notes
------------
* Nothing is loaded at import or start-up. Each dataset is loaded on first use.
* The Fashion-MNIST sample (a small uint8 array) is cached once per process;
  float32 conversion happens per request on the selected rows only.
* Row identifiers, labels and feature names travel with every dataset so any
  result can be traced back to a source row.
"""
from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config import Config
from utils.errors import NotFoundError, ValidationError
from utils.image_utils import png_data_uri, to_uint8_display

FASHION_CLASS_NAMES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
FASHION_FULL_STATS = {"total": 70000, "train": 60000, "test": 10000, "image_shape": [28, 28], "features": 784, "classes": 10}
MIN_SAMPLES = {"pca": 3, "tsne": 10, "umap": 10, "compare": 10}
MAX_LABEL_CATEGORIES = 30
# Labels that are ordered bins along a manifold (position on the roll), so the UI uses an ordinal one-hue ramp, not categorical hues.
ORDINAL_LABEL_DATASETS = ("swiss_roll", "s_curve")


@dataclass
class Dataset:
    """A dataset slice with full traceability metadata."""

    id: str
    name: str
    description: str
    X: np.ndarray                      # (n, p) float32 (NaN allowed only for custom uploads, pre-imputation)
    y: np.ndarray | None               # integer class codes or None
    row_ids: np.ndarray                # (n,) str - stable source identifiers
    feature_names: list[str]
    class_names: list[str] | None = None
    image_shape: tuple[int, int] | None = None
    pixel_white: float = 1.0           # value rendered as white when displaying images
    source: dict[str, str] = field(default_factory=dict)
    splits: np.ndarray | None = None   # Fashion only: 0 = fit (train-derived), 1 = held-out (test-derived)
    is_custom: bool = False
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def n_rows(self) -> int:
        return int(self.X.shape[0])

    @property
    def n_features(self) -> int:
        return int(self.X.shape[1])

    @property
    def n_classes(self) -> int | None:
        return None if self.y is None else int(len(np.unique(self.y)))

    @property
    def is_image(self) -> bool:
        return self.image_shape is not None

    def subset(self, idx: np.ndarray) -> "Dataset":
        return Dataset(
            id=self.id, name=self.name, description=self.description, X=self.X[idx],
            y=None if self.y is None else self.y[idx], row_ids=self.row_ids[idx], feature_names=self.feature_names,
            class_names=self.class_names, image_shape=self.image_shape, pixel_white=self.pixel_white, source=self.source,
            splits=None if self.splits is None else self.splits[idx], is_custom=self.is_custom, extra=self.extra)

    def label_name(self, code: int) -> str:
        if self.class_names and 0 <= code < len(self.class_names):
            return self.class_names[code]
        return str(code)


# --------------------------------------------------------------------- registry
_SKLEARN_SOURCE = {"provider": "scikit-learn bundled copy", "note": "Original data from the UCI Machine Learning Repository; see DATASET_CREDITS.md."}

REGISTRY: dict[str, dict[str, Any]] = {
    "fashion_mnist": {
        "name": "Fashion-MNIST", "kind": "image", "primary": True,
        "description": "Zalando article images: 28x28 grayscale, 784 pixel features, 10 clothing classes. The app bundles a small deterministic stratified sample of the official dataset.",
    },
    "digits": {"name": "scikit-learn Digits", "kind": "image", "rows": 1797, "features": 64, "classes": 10,
               "description": "8x8 grayscale handwritten digits (UCI Optical Recognition of Handwritten Digits), pixel values 0-16."},
    "iris": {"name": "Iris", "kind": "tabular", "rows": 150, "features": 4, "classes": 3,
             "description": "Fisher's iris flowers: 4 measurements, 3 species. A classic low-dimensional baseline."},
    "wine": {"name": "Wine", "kind": "tabular", "rows": 178, "features": 13, "classes": 3,
             "description": "Chemical analysis of wines from 3 cultivars (13 numeric features, very different scales - scaling matters)."},
    "breast_cancer": {"name": "Breast Cancer Wisconsin (Diagnostic)", "kind": "tabular", "rows": 569, "features": 30, "classes": 2,
                      "description": "30 numeric cell-nucleus measurements labelled malignant / benign. For visualisation only - not a diagnostic tool."},
    "swiss_roll": {"name": "Swiss Roll (synthetic)", "kind": "synthetic", "rows": 1500, "features": 3, "classes": 6,
                   "description": "A 2-D sheet rolled up in 3-D (noise 0.05, seed 42). Colours are 6 equal-count bins of position along the roll - a classic non-linear manifold."},
    "s_curve": {"name": "S-Curve (synthetic)", "kind": "synthetic", "rows": 1500, "features": 3, "classes": 6,
                "description": "A 2-D sheet bent into an S shape in 3-D (noise 0.05, seed 42). Colours are 6 equal-count bins along the curve."},
    "blobs": {"name": "Gaussian Blobs (synthetic)", "kind": "synthetic", "rows": 1000, "features": 10, "classes": 5,
              "description": "5 isotropic Gaussian clusters in 10-D (cluster_std 2.0, seed 42): well-separated clusters hidden in 10 dimensions."},
}
BUILTIN_IDS = tuple(REGISTRY)

_FASHION_LOCK = threading.Lock()
_FASHION_CACHE: dict[str, Any] = {}


def load_fashion_arrays(path: Path) -> dict[str, np.ndarray]:
    key = f"{path}:{path.stat().st_mtime_ns}" if path.exists() else str(path)
    with _FASHION_LOCK:
        if _FASHION_CACHE.get("key") == key:
            return _FASHION_CACHE["arrays"]
        if not path.exists():
            raise NotFoundError("The Fashion-MNIST sample is missing. Run: python scripts/prepare_data.py", code="dataset_unavailable")
        with np.load(path, allow_pickle=False) as npz:  # allow_pickle=False: never deserialise pickles
            arrays = {k: npz[k] for k in ("X", "y", "split", "source_index")}
        _FASHION_CACHE.clear()
        _FASHION_CACHE.update(key=key, arrays=arrays)
        return arrays


def fashion_available(cfg: Config) -> bool:
    return cfg.fashion_sample_path.exists()


def _fashion_metadata(cfg: Config) -> dict[str, Any]:
    p = cfg.metadata_dir / "fashion_mnist.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def load_dataset(dataset_id: str, cfg: Config, split: str = "fit") -> Dataset:
    """Load a built-in dataset. ``split`` only affects Fashion-MNIST (``fit`` | ``heldout`` | ``all``)."""
    if dataset_id not in REGISTRY:
        raise NotFoundError(f"Unknown dataset '{dataset_id}'.", code="unknown_dataset")
    info = REGISTRY[dataset_id]
    if dataset_id == "fashion_mnist":
        return _load_fashion(cfg, split)
    from sklearn import datasets as skd  # imported lazily to keep start-up light

    source = dict(_SKLEARN_SOURCE)
    class_names: list[str] | None = None
    image_shape = None
    white = 1.0
    if dataset_id == "digits":
        d = skd.load_digits()
        X, y = d.data.astype(np.float32), d.target.astype(np.int64)
        names = [f"pixel_{r}_{c}" for r in range(8) for c in range(8)]
        class_names, image_shape, white = [str(i) for i in range(10)], (8, 8), 16.0
    elif dataset_id in {"iris", "wine", "breast_cancer"}:
        d = {"iris": skd.load_iris, "wine": skd.load_wine, "breast_cancer": skd.load_breast_cancer}[dataset_id]()
        X, y = d.data.astype(np.float32), d.target.astype(np.int64)
        names, class_names = [str(n) for n in d.feature_names], [str(n) for n in d.target_names]
    elif dataset_id in {"swiss_roll", "s_curve"}:
        maker = skd.make_swiss_roll if dataset_id == "swiss_roll" else skd.make_s_curve
        X, t = maker(n_samples=1500, noise=0.05, random_state=42)
        X = X.astype(np.float32)
        order = np.argsort(np.argsort(t))                       # rank of each point along the manifold
        y = (order * 6 // len(t)).astype(np.int64)              # 6 equal-count bins
        names = ["x", "y", "z"]
        class_names = [f"segment {i + 1}" for i in range(6)]
        source = {"provider": "scikit-learn generator", "note": f"sklearn.datasets.{maker.__name__}(n_samples=1500, noise=0.05, random_state=42)"}
    else:  # blobs
        X, y = skd.make_blobs(n_samples=1000, n_features=10, centers=5, cluster_std=2.0, random_state=42)
        X, y = X.astype(np.float32), y.astype(np.int64)
        names = [f"feature_{i + 1}" for i in range(10)]
        class_names = [f"blob {i + 1}" for i in range(5)]
        source = {"provider": "scikit-learn generator", "note": "sklearn.datasets.make_blobs(n_samples=1000, n_features=10, centers=5, cluster_std=2.0, random_state=42)"}
    row_ids = np.array([f"{dataset_id}-{i}" for i in range(len(X))])
    return Dataset(id=dataset_id, name=info["name"], description=info["description"], X=X, y=y, row_ids=row_ids,
                   feature_names=names, class_names=class_names, image_shape=image_shape, pixel_white=white, source=source)


def _load_fashion(cfg: Config, split: str) -> Dataset:
    if split not in {"fit", "heldout", "all"}:
        raise ValidationError("split must be one of: fit, heldout, all.", field="split")
    a = load_fashion_arrays(cfg.fashion_sample_path)
    mask = np.ones(len(a["y"]), bool) if split == "all" else (a["split"] == (0 if split == "fit" else 1))
    pos = np.flatnonzero(mask)
    X = (a["X"][pos].astype(np.float32)) / 255.0                # normalise 0-255 -> 0-1 (project default)
    prefix = np.where(a["split"][pos] == 0, "train", "test")
    row_ids = np.array([f"{p}-{i}" for p, i in zip(prefix, a["source_index"][pos])])
    meta = _fashion_metadata(cfg)
    return Dataset(
        id="fashion_mnist", name=REGISTRY["fashion_mnist"]["name"], description=REGISTRY["fashion_mnist"]["description"],
        X=X, y=a["y"][pos].astype(np.int64), row_ids=row_ids, feature_names=[f"pixel_{i}" for i in range(784)],
        class_names=FASHION_CLASS_NAMES, image_shape=(28, 28), pixel_white=1.0,
        source={"provider": "Zalando Research", "url": "https://github.com/zalandoresearch/fashion-mnist", "license": "MIT (c) 2017 Zalando SE"},
        splits=a["split"][pos].astype(np.int8),
        extra={"split": split, "sample_meta": meta.get("sample", {})})


def list_datasets(cfg: Config) -> list[dict[str, Any]]:
    out = []
    meta = _fashion_metadata(cfg)
    for ds_id, info in REGISTRY.items():
        row: dict[str, Any] = {"id": ds_id, "name": info["name"], "kind": info["kind"], "description": info["description"],
                               "is_image": info["kind"] == "image", "primary": bool(info.get("primary"))}
        if ds_id == "fashion_mnist":
            sample = meta.get("sample", {})
            row.update(rows=sample.get("total"), features=784, classes=10, available=fashion_available(cfg),
                       full_source=FASHION_FULL_STATS,
                       sample={"fit_total": sample.get("fit_split", {}).get("total"), "heldout_total": sample.get("heldout_split", {}).get("total")},
                       note="`rows` is the bundled sample actually used by this app; `full_source` describes the complete official dataset.")
        else:
            row.update(rows=info["rows"], features=info["features"], classes=info["classes"], available=True)
        out.append(row)
    return out


# ----------------------------------------------------------------- row selection
def select_rows(ds: Dataset, n: int, seed: int, classes: list[int] | None = None) -> np.ndarray:
    """Deterministic (seeded), class-proportional subsample. Returns sorted row positions."""
    rng = np.random.default_rng(seed)
    pool = np.arange(ds.n_rows)
    if classes is not None and ds.y is not None:
        pool = pool[np.isin(ds.y[pool], classes)]
        if len(pool) == 0:
            raise ValidationError("The selected classes contain no rows.", field="classes", code="empty_selection")
    if n >= len(pool):
        return pool
    if ds.y is None:
        return np.sort(rng.choice(pool, size=n, replace=False))
    labels = ds.y[pool]
    uniq, counts = np.unique(labels, return_counts=True)
    quota = n * counts / counts.sum()
    take = np.floor(quota).astype(int)
    for i in np.argsort(-(quota - take))[: n - take.sum()]:      # largest-remainder rounding -> exactly n rows
        take[i] += 1
    picks = [rng.choice(pool[labels == c], size=min(t, cnt), replace=False) for c, t, cnt in zip(uniq, take, counts) if t > 0]
    return np.sort(np.concatenate(picks))


# ------------------------------------------------------------------ custom CSV
def build_custom_dataset(df: pd.DataFrame, params: dict, cfg: Config) -> tuple[Dataset, list[str]]:
    """Turn a validated DataFrame into a Dataset using the user's column choices."""
    warnings: list[str] = []
    cols = list(df.columns)
    label_col = params.get("label_column") or None
    id_col = params.get("id_column") or None
    for name, value in (("label_column", label_col), ("id_column", id_col)):
        if value is not None and value not in cols:
            raise ValidationError(f"{name} '{str(value)[:60]}' is not a column in the file.", field=name, code="unknown_column")
    if label_col and id_col and label_col == id_col:
        raise ValidationError("label_column and id_column must differ.", field="label_column")

    requested = params.get("feature_columns")
    if requested is not None:
        if not isinstance(requested, list) or not all(isinstance(c, str) for c in requested):
            raise ValidationError("feature_columns must be a list of column names.", field="feature_columns", code="invalid_type")
        unknown = [c for c in requested if c not in cols]
        if unknown:
            raise ValidationError(f"Unknown feature column(s): {', '.join(u[:40] for u in unknown[:5])}.", field="feature_columns", code="unknown_column")
        if label_col in requested or id_col in requested:
            raise ValidationError("The label/id column cannot also be a feature.", field="feature_columns")
        candidates = list(dict.fromkeys(requested))
    else:
        candidates = [c for c in cols if c not in (label_col, id_col)]

    numeric: dict[str, np.ndarray] = {}
    for c in candidates:
        col = df[c]
        coerced = pd.to_numeric(col, errors="coerce")
        non_null = col.notna().sum()
        if non_null == 0:
            numeric[c] = coerced.to_numpy(dtype=np.float64)       # all-missing: pipeline reports & drops it
        elif coerced.notna().sum() < non_null:                    # contains non-numeric text
            if requested is not None:
                raise ValidationError(f"Column '{c[:60]}' contains non-numeric values and cannot be used as a feature.", field="feature_columns", code="non_numeric_column")
            warnings.append(f"Column '{c[:60]}' is non-numeric and was ignored.")
        else:
            numeric[c] = coerced.to_numpy(dtype=np.float64)
    if len(numeric) < 2:
        raise ValidationError("At least 2 numeric feature columns are required.", field="feature_columns", code="too_few_features")
    if len(numeric) > cfg.max_upload_features:
        raise ValidationError(f"{len(numeric)} numeric features selected; the limit is {cfg.max_upload_features}.", field="feature_columns", code="too_many_features")
    if len(df) < MIN_SAMPLES["pca"]:
        raise ValidationError(f"At least {MIN_SAMPLES['pca']} rows are required.", field="file", code="insufficient_samples")

    names = list(numeric)
    X = np.column_stack([numeric[c] for c in names]).astype(np.float32)   # inf/NaN preserved for the pipeline to report

    y = class_names = None
    if label_col:
        lab = df[label_col].astype("string").fillna("(missing)")
        cats = sorted(lab.unique().tolist())
        if len(cats) > MAX_LABEL_CATEGORIES:
            warnings.append(f"Label column '{label_col[:40]}' has {len(cats)} distinct values (> {MAX_LABEL_CATEGORIES}); it looks continuous and was not used for colouring.")
        elif len(cats) < 2:
            warnings.append("Label column has a single value; points are not coloured by class.")
        else:
            lookup = {c: i for i, c in enumerate(cats)}
            y = lab.map(lookup).to_numpy(dtype=np.int64)
            class_names = [str(c)[:60] for c in cats]
    if id_col:
        ids = df[id_col].astype("string").fillna("").to_numpy()
        row_ids = np.array([f"{str(v)[:60]}" if str(v) else f"row-{i + 1}" for i, v in enumerate(ids)])
        if len(set(row_ids.tolist())) != len(row_ids):
            warnings.append("The id column contains duplicates; row positions were appended to keep identifiers unique.")
            row_ids = np.array([f"{v}#{i + 1}" for i, v in enumerate(row_ids)])
    else:
        row_ids = np.array([f"row-{i + 1}" for i in range(len(df))])

    ds = Dataset(id="custom", name="Uploaded CSV", description="User-uploaded CSV (processed in memory, never stored).", X=X, y=y,
                 row_ids=row_ids, feature_names=names, class_names=class_names, is_custom=True,
                 source={"provider": "user upload"})
    return ds, warnings


def inspect_dataframe(df: pd.DataFrame, cfg: Config) -> dict[str, Any]:
    """Column-level report shown after upload (types, missing, infinite, constant, suggestions)."""
    cols = []
    for c in df.columns:
        col = df[c]
        coerced = pd.to_numeric(col, errors="coerce")
        non_null = int(col.notna().sum())
        is_numeric = non_null > 0 and int(coerced.notna().sum()) == non_null
        arr = coerced.to_numpy(dtype=np.float64) if is_numeric else None
        n_unique = int(col.nunique(dropna=True))
        cols.append({
            "name": c, "numeric": bool(is_numeric), "missing": int(col.isna().sum()),
            "infinite": int(np.isinf(arr).sum()) if arr is not None else 0,
            "constant": bool(n_unique <= 1), "unique": n_unique,
            "label_candidate": bool((not is_numeric and 2 <= n_unique <= MAX_LABEL_CATEGORIES) or (is_numeric and 2 <= n_unique <= 12 and bool(np.all(arr[~np.isnan(arr)] == np.round(arr[~np.isnan(arr)]))))),
        })
    preview = df.head(10).astype(object).where(df.head(10).notna(), None)
    return {
        "rows": int(len(df)), "columns": int(df.shape[1]), "column_info": cols,
        "numeric_columns": [c["name"] for c in cols if c["numeric"]],
        "preview": {"columns": list(df.columns), "rows": [[None if v is None else str(v)[:60] for v in r] for r in preview.itertuples(index=False)]},
        "total_missing": int(df.isna().sum().sum()),
    }


# ------------------------------------------------------------------- summaries
def _image_uri(ds: Dataset, vec: np.ndarray, scale: int) -> str:
    img = to_uint8_display(vec.reshape(ds.image_shape), ds.pixel_white)
    return png_data_uri(img, scale)


def sample_images(ds: Dataset, n: int, seed: int) -> list[dict[str, Any]]:
    if not ds.is_image:
        return []
    rng = np.random.default_rng(seed)
    pos = np.sort(rng.choice(ds.n_rows, size=min(n, ds.n_rows), replace=False))
    scale = 4 if ds.image_shape[0] >= 20 else 12
    return [{"id": str(ds.row_ids[i]), "label": None if ds.y is None else int(ds.y[i]),
             "label_name": None if ds.y is None else ds.label_name(int(ds.y[i])), "image": _image_uri(ds, ds.X[i], scale)} for i in pos]


def class_mean_images(ds: Dataset) -> list[dict[str, Any]]:
    if not ds.is_image or ds.y is None:
        return []
    scale = 4 if ds.image_shape[0] >= 20 else 12
    return [{"label": int(c), "label_name": ds.label_name(int(c)), "image": _image_uri(ds, ds.X[ds.y == c].mean(axis=0), scale)} for c in np.unique(ds.y)]


def find_row(ds: Dataset, row_id: str) -> int:
    hits = np.flatnonzero(ds.row_ids == row_id)
    if len(hits) == 0:
        raise NotFoundError(f"Row '{row_id[:60]}' was not found in {ds.name}.", code="row_not_found")
    return int(hits[0])


def row_detail(ds: Dataset, pos: int) -> dict[str, Any]:
    out: dict[str, Any] = {"id": str(ds.row_ids[pos]), "label": None if ds.y is None else int(ds.y[pos]),
                           "label_name": None if ds.y is None else ds.label_name(int(ds.y[pos])), "dataset": ds.id}
    if ds.is_image:
        out["image"] = _image_uri(ds, ds.X[pos], 8 if ds.image_shape[0] >= 20 else 20)
    else:
        out["features"] = {n: float(v) for n, v in zip(ds.feature_names[:30], ds.X[pos][:30])}
    return out


def dataset_summary(ds: Dataset, cfg: Config, *, n: int, seed: int, classes: list[int] | None) -> dict[str, Any]:
    """Everything the Dataset Explorer needs, computed on a seeded sample of the dataset."""
    idx = select_rows(ds, n, seed, classes)
    sub = ds.subset(idx)
    X = sub.X.astype(np.float64)

    class_dist = None
    if sub.y is not None:
        codes, counts = np.unique(sub.y, return_counts=True)
        class_dist = [{"label": int(c), "name": sub.label_name(int(c)), "count": int(k)} for c, k in zip(codes, counts)]

    missing = {"total_missing": int(np.isnan(X).sum()), "features_with_missing": int((np.isnan(X).sum(axis=0) > 0).sum()),
               "percent_missing": round(float(np.isnan(X).mean() * 100), 4)}

    out: dict[str, Any] = {
        "id": ds.id, "name": ds.name, "description": ds.description, "source": ds.source,
        "rows_available": ds.n_rows, "rows_in_view": sub.n_rows, "features": sub.n_features, "classes": sub.n_classes,
        "is_image": sub.is_image, "image_shape": list(sub.image_shape) if sub.image_shape else None,
        "class_names": sub.class_names, "ordinal_labels": ds.id in ORDINAL_LABEL_DATASETS, "class_distribution": class_dist, "missing": missing,
        "view": {"sample_size": int(sub.n_rows), "seed": seed, "classes": classes},
    }
    if ds.id == "fashion_mnist":
        out["full_source"] = FASHION_FULL_STATS
        out["sample_note"] = (f"The app bundles {ds.n_rows:,} of the 70,000 official images (split: {ds.extra.get('split')}); "
                              f"this view shows {sub.n_rows:,} of them.")

    if sub.is_image:
        flat = X.ravel() / sub.pixel_white
        out["pixel_summary"] = {"mean": round(float(flat.mean()), 4), "std": round(float(flat.std()), 4), "min": round(float(flat.min()), 4),
                                "max": round(float(flat.max()), 4), "percent_zero": round(float((flat == 0).mean() * 100), 2)}
        hist, edges = np.histogram(flat, bins=20, range=(0, 1))
        out["feature_distributions"] = [{"name": "pixel intensity (all pixels, normalised 0-1)", "counts": hist.tolist(), "edges": np.round(edges, 3).tolist()}]
        out["sample_images"] = sample_images(sub, 24, seed)
        out["class_mean_images"] = class_mean_images(sub)
        out["numeric_summary"] = None
        out["correlation"] = None
        out["correlation_note"] = f"A {sub.n_features}x{sub.n_features} pixel correlation matrix is too large to be readable; use the PCA laboratory to see structure."
    else:
        desc = pd.DataFrame(X, columns=sub.feature_names).describe().T
        out["numeric_summary"] = [{"feature": str(name), **{k: (None if not np.isfinite(v) else round(float(v), 4)) for k, v in row.items()}} for name, row in desc.iterrows()]
        feats = sub.feature_names[:8]
        dists = []
        for j, name in enumerate(feats):
            hist, edges = np.histogram(X[:, j][~np.isnan(X[:, j])], bins=20)
            dists.append({"name": name, "counts": hist.tolist(), "edges": np.round(edges, 4).tolist()})
        out["feature_distributions"] = dists
        if sub.n_features <= 30 and sub.n_rows >= 3:
            corr = pd.DataFrame(X, columns=sub.feature_names).corr().fillna(0.0).to_numpy()
            out["correlation"] = {"features": sub.feature_names, "matrix": np.round(corr, 3).tolist()}
        else:
            out["correlation"] = None
            out["correlation_note"] = "Correlation heatmap is shown only for datasets with at most 30 numeric features."
        out["sample_images"] = []
        out["class_mean_images"] = []
    return out


def dataset_preview(ds: Dataset, n: int, seed: int, classes: list[int] | None) -> dict[str, Any]:
    idx = select_rows(ds, n, seed, classes)
    sub = ds.subset(idx)
    cols = ["id"] + (["label", "label_name"] if sub.y is not None else [])
    if sub.is_image:
        shown = 10
        cols += sub.feature_names[:shown]
        note = f"Showing the first {shown} of {sub.n_features} pixel columns (values normalised to 0-1 for Fashion-MNIST)."
    else:
        cols += sub.feature_names[:30]
        note = None
    rows = []
    for i in range(sub.n_rows):
        r: list[Any] = [str(sub.row_ids[i])]
        if sub.y is not None:
            r += [int(sub.y[i]), sub.label_name(int(sub.y[i]))]
        r += [round(float(v), 4) for v in sub.X[i][: (10 if sub.is_image else 30)]]
        rows.append(r)
    return {"columns": cols, "rows": rows, "note": note, "rows_in_view": sub.n_rows}


# --------------------------------------------------------------- shared helpers
def default_scaling(ds: Dataset) -> str:
    """Sensible default: raw normalised pixels for images/synthetic geometry, z-score for mixed-scale tabular data."""
    if ds.is_image or REGISTRY.get(ds.id, {}).get("kind") == "synthetic":
        return "none"
    return "standard"


def points_payload(ids: np.ndarray, labels: np.ndarray | None, coords: np.ndarray, decimals: int = 4) -> dict[str, Any]:
    """Columnar point cloud (smaller than a list of dicts). ``coords`` is (n, 2) or (n, 3)."""
    c = np.round(np.asarray(coords, dtype=np.float64), decimals)
    return {"ids": [str(i) for i in ids], "labels": None if labels is None else [int(v) for v in labels],
            "x": c[:, 0].tolist(), "y": c[:, 1].tolist(), "z": c[:, 2].tolist() if c.shape[1] > 2 else None}


def dataset_header(ds: Dataset, sample_n: int) -> dict[str, Any]:
    return {"id": ds.id, "name": ds.name, "is_image": ds.is_image, "class_names": ds.class_names, "rows_available": ds.n_rows,
            "ordinal_labels": ds.id in ORDINAL_LABEL_DATASETS,
            "rows_used": int(sample_n), "source": ds.source}


def row_detail_for(cfg: Config, dataset_id: str, row_id: str) -> dict[str, Any]:
    """Image + label for one traceable row id (used when a point is clicked in a plot).

    Fashion-MNIST is looked up directly in the compact uint8 arrays so a click
    never converts the whole sample to float32.
    """
    if dataset_id == "fashion_mnist":
        kind, _, num = row_id.partition("-")
        if kind not in {"train", "test"} or not num.isdigit():
            raise NotFoundError(f"Row '{row_id[:60]}' was not found in Fashion-MNIST.", code="row_not_found")
        a = load_fashion_arrays(cfg.fashion_sample_path)
        hit = np.flatnonzero((a["split"] == (0 if kind == "train" else 1)) & (a["source_index"] == int(num)))
        if len(hit) == 0:
            raise NotFoundError(f"Row '{row_id[:60]}' is not in the bundled sample.", code="row_not_found")
        pos = int(hit[0])
        tiny = Dataset(id="fashion_mnist", name="Fashion-MNIST", description="", X=(a["X"][pos : pos + 1].astype(np.float32) / 255.0),
                       y=a["y"][pos : pos + 1].astype(np.int64), row_ids=np.array([row_id]), feature_names=[], class_names=FASHION_CLASS_NAMES,
                       image_shape=(28, 28))
        return row_detail(tiny, 0)
    ds = load_dataset(dataset_id, cfg)
    return row_detail(ds, find_row(ds, row_id))
