"""Server-side export builders (CSV / JSON / printable report).

The API is stateless, so the browser sends back the result object it received
from a ``/api/reduce/*``, ``/api/compare``, or ``/api/images/*`` call. Because
that payload crosses a trust boundary it is structurally validated here before
anything is written, every CSV cell goes through ``safe_csv_cell``
(formula-injection protection), optional report previews are strictly validated
as bounded raster data URIs, and the HTML report is rendered with Jinja
autoescaping.
"""
from __future__ import annotations

import json
import math
import re
from typing import Any

from config import APP_VERSION
from utils.errors import ValidationError
from utils.serialization import build_csv, safe_filename, to_jsonable, utc_now

ALGORITHMS = {"pca": "PC", "tsne": "tSNE", "umap": "UMAP"}
ALL_ALGORITHMS = {*ALGORITHMS, "comparison", "image_compression", "target_file_size"}
MAX_EXPORT_ROWS = 50_000
MAX_DEPTH = 6
MAX_PREVIEW_URI_CHARS = 900_000
_SAFE_DATA_URI_RE = re.compile(r"^data:image/(png|jpeg|webp);base64,[A-Za-z0-9+/=]+$")


def _clean(obj: Any, depth: int = 0) -> Any:
    """Keep only JSON primitives, bounded depth and bounded list sizes (defence in depth for echoed client data)."""
    if depth > MAX_DEPTH:
        return None
    if obj is None or isinstance(obj, (bool, int, float)):
        return obj
    if isinstance(obj, str):
        return obj[:1200]
    if isinstance(obj, dict):
        return {str(k)[:100]: _clean(v, depth + 1) for k, v in list(obj.items())[:200]}
    if isinstance(obj, list):
        return [_clean(v, depth + 1) for v in obj[:MAX_EXPORT_ROWS]]
    return None


def _safe_preview_uri(val: Any) -> str | None:
    if not isinstance(val, str) or len(val) > MAX_PREVIEW_URI_CHARS:
        return None
    if _SAFE_DATA_URI_RE.match(val):
        return val
    return None


def _extract_report_previews(result: dict) -> list[dict[str, str]]:
    """Extract validated, bounded raster previews for printable reports."""
    out: list[dict[str, str]] = []
    algo = result.get("algorithm")
    if algo == "image_compression":
        imgs = result.get("images") or {}
        if isinstance(imgs, dict):
            specs = [
                ("Original (processed)" if result.get("method") == "svd" else "Uploaded preview", "original_display"),
                ("28×28 model input", "model_input"),
                ("Reconstruction", "reconstruction"),
                ("Pixel error heatmap", "error_heatmap"),
            ]
            for label, key in specs:
                uri = _safe_preview_uri(imgs.get(key))
                if uri:
                    out.append({"label": label, "uri": uri})
    elif algo == "target_file_size":
        uri = _safe_preview_uri(result.get("preview_data_uri"))
        if uri:
            out.append({"label": f"Compressed {str(result.get('output_format', '')).upper()} preview", "uri": uri})
    return out


def _require_result(result: Any) -> dict:
    if not isinstance(result, dict) or result.get("algorithm") not in ALL_ALGORITHMS:
        raise ValidationError("Export payload must be a result object returned by DimenLab.", code="invalid_export_payload", field="result")
    return result


def _numeric_list(values: Any, name: str) -> list[float]:
    if not isinstance(values, list) or len(values) > MAX_EXPORT_ROWS or not all(
        isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) for v in values
    ):
        raise ValidationError(f"'{name}' must be a list of finite numbers.", code="invalid_export_payload", field=name)
    return values


def _points(result: dict) -> tuple[list[str], list[int] | None, dict[str, list[float]]]:
    """Return ids, labels and named coordinate columns for single-method or comparison results."""
    if result["algorithm"] in {"image_compression", "target_file_size"}:
        raise ValidationError("Point coordinate export is not applicable to image compression results.", code="not_applicable", field="result")
    if result["algorithm"] == "comparison":
        shared = result.get("shared") or {}
        ids, labels = shared.get("ids"), shared.get("labels")
        cols: dict[str, list[float]] = {}
        for method, body in (result.get("methods") or {}).items():
            if method not in ALGORITHMS:
                continue
            coords = (body or {}).get("coords") or {}
            for axis, key in enumerate("xyz", start=1):
                if coords.get(key) is not None:
                    cols[f"{ALGORITHMS[method]}{axis}"] = _numeric_list(coords[key], f"{method}.{key}")
    else:
        pts = result.get("points") or {}
        ids, labels = pts.get("ids"), pts.get("labels")
        prefix = ALGORITHMS[result["algorithm"]]
        cols = {f"{prefix}{axis}": _numeric_list(pts[key], key) for axis, key in enumerate("xyz", start=1) if pts.get(key) is not None}
    if not isinstance(ids, list) or not cols or len(ids) > MAX_EXPORT_ROWS:
        raise ValidationError("Export payload has no point data.", code="invalid_export_payload", field="points")
    ids = [str(i) for i in ids]
    if any(len(v) != len(ids) for v in cols.values()) or (labels is not None and (not isinstance(labels, list) or len(labels) != len(ids))):
        raise ValidationError("Point arrays have inconsistent lengths.", code="invalid_export_payload", field="points")
    return ids, labels, cols


def embedding_csv(result: Any) -> tuple[str, str]:
    """Transformed dataset: original row id + label + embedding coordinates."""
    result = _require_result(result)
    ids, labels, cols = _points(result)
    names = result.get("label_names")
    header = ["row_id"] + (["label", "label_name"] if labels is not None else []) + list(cols)
    rows = []
    for i, rid in enumerate(ids):
        row: list[Any] = [rid]
        if labels is not None:
            lab = labels[i]
            row += [lab, names[lab] if isinstance(names, list) and isinstance(lab, int) and 0 <= lab < len(names) else str(lab)]
        row += [c[i] for c in cols.values()]
        rows.append(row)
    ds = (result.get("dataset") or {}).get("id", "dataset")
    return build_csv(header, rows), safe_filename(f"dimenlab_{result['algorithm']}_{ds}_embedding") + ".csv"


def variance_csv(result: Any) -> tuple[str, str]:
    result = _require_result(result)
    var = result.get("variance")
    if result["algorithm"] != "pca" or not isinstance(var, dict):
        raise ValidationError("Explained-variance export is only available for PCA results.", code="not_applicable", field="result")
    evr, cum, eig = (_numeric_list(var.get(k), k) for k in ("explained_variance_ratio", "cumulative", "eigenvalues"))
    rows = [[i + 1, eig[i], evr[i], cum[i]] for i in range(min(len(evr), len(cum), len(eig)))]
    ds = (result.get("dataset") or {}).get("id", "dataset")
    return build_csv(["component", "eigenvalue", "explained_variance_ratio", "cumulative_explained_variance"], rows), safe_filename(f"dimenlab_pca_{ds}_variance") + ".csv"


def summary(result: Any) -> dict[str, Any]:
    """Experiment metadata shared by the JSON exports and the printable report."""
    result = _require_result(result)
    if result["algorithm"] == "image_compression":
        return {
            "app": "DimenLab", "version": APP_VERSION, "exported_utc": utc_now(),
            "algorithm": "image_compression",
            "method": _clean(result.get("method")),
            "method_label": _clean(result.get("method_label")),
            "equation": _clean(result.get("equation")),
            "result_mode": "live",
            "dataset": {"id": _clean(result.get("method") or "image"), "name": _clean(result.get("method_label") or "Image compression"),
                        "samples_used": 1, "rows_available": 1},
            "dimensions": _clean(result.get("dimensions")),
            "rank": _clean(result.get("rank")),
            "recommendation": _clean(result.get("recommendation")),
            "storage": _clean(result.get("storage")),
            "preprocessing": {
                "color_mode": _clean(((result.get("dimensions") or {}).get("processed") or {}).get("mode")),
                "resized_for_safety": _clean((result.get("dimensions") or {}).get("was_resized")),
                "metadata_stripped": True,
                "exif_oriented": True,
            },
            "parameters": _clean(result.get("params")) or {},
            "random_seed": None,
            "execution_time_seconds": _clean(result.get("timing")),
            "provenance": _clean(result.get("model_info")),
        }
    if result["algorithm"] == "target_file_size":
        return {
            "app": "DimenLab", "version": APP_VERSION, "exported_utc": utc_now(),
            "algorithm": "target_file_size",
            "method_label": _clean(result.get("method_label")),
            "equation": "Codec transform + quantization + entropy coding",
            "result_mode": "live",
            "dataset": {"id": _clean(result.get("output_format") or "codec"), "name": _clean(result.get("method_label") or "Target file size"),
                        "samples_used": 1, "rows_available": 1},
            "dimensions": {"original": _clean(result.get("original_dimensions")), "output": _clean(result.get("output_dimensions")),
                           "was_resized": _clean(result.get("was_resized"))},
            "preprocessing": {"metadata_stripped": True, "exif_oriented": True},
            "parameters": {
                "output_format": _clean(result.get("output_format")),
                "target_bytes": _clean(result.get("target_bytes")),
                "quality_used": _clean(result.get("quality_used")),
                "allow_resize": _clean(result.get("allow_resize")),
                "search_attempts": _clean(result.get("search_attempts")),
            },
            "random_seed": None,
            "execution_time_seconds": _clean(result.get("timing")),
            "provenance": None,
        }
    ds = result.get("dataset") or {}
    params = _clean(result.get("params")) or {}
    shared = result.get("shared") or {}
    return {
        "app": "DimenLab", "version": APP_VERSION, "exported_utc": utc_now(),
        "algorithm": result["algorithm"],
        "result_mode": "precomputed" if result.get("mode") == "precomputed" else "live",
        "dataset": {"id": _clean(ds.get("id")), "name": _clean(ds.get("name")), "samples_used": _clean(ds.get("rows_used") or shared.get("samples")),
                    "rows_available": _clean(ds.get("rows_available"))},
        "dimensions": _clean(result.get("dimensions")) or {"input_features": _clean(shared.get("input_features")), "output": _clean(shared.get("output_dimensions"))},
        "preprocessing": _clean(result.get("preprocessing")),
        "parameters": params,
        "random_seed": params.get("seed", shared.get("seed")) if isinstance(params, dict) else shared.get("seed"),
        "execution_time_seconds": _clean(result.get("timing")),
        "provenance": _clean(result.get("provenance")),
    }


def config_json(result: Any) -> tuple[str, str]:
    s = summary(result)
    ds = s["dataset"].get("id") or "dataset"
    return json.dumps(to_jsonable(s), indent=2), safe_filename(f"dimenlab_{s['algorithm']}_{ds}_config") + ".json"


def _metrics_block(result: dict) -> dict[str, Any]:
    if result["algorithm"] == "image_compression":
        return {"metrics": _clean(result.get("metrics")),
                "metrics_display_clipped": _clean(result.get("metrics_display_clipped")),
                "storage": _clean(result.get("storage")),
                "rank": _clean(result.get("rank")),
                "recommendation": _clean(result.get("recommendation"))}
    if result["algorithm"] == "target_file_size":
        return {
            "codec_summary": {
                "original_bytes": _clean(result.get("original_bytes")),
                "target_bytes": _clean(result.get("target_bytes")),
                "output_bytes": _clean(result.get("output_bytes")),
                "reduction_pct": _clean(result.get("reduction_pct")),
                "target_achieved": _clean(result.get("target_achieved")),
                "quality_used": _clean(result.get("quality_used")),
                "output_format": _clean(result.get("output_format")),
                "was_resized": _clean(result.get("was_resized")),
            },
            "metrics": _clean(result.get("metrics")),
            "metrics_note": _clean(result.get("metrics_note")),
        }
    if result["algorithm"] == "comparison":
        return {m: _clean((b or {}).get("metrics")) for m, b in (result.get("methods") or {}).items() if m in ALGORITHMS}
    return {"metrics": _clean(result.get("metrics")), "not_applicable": _clean(result.get("not_applicable")),
            "reconstruction_curve": _clean(result.get("reconstruction_curve")) if result["algorithm"] == "pca" else None}


def metrics_json(result: Any) -> tuple[str, str]:
    result = _require_result(result)
    s = summary(result)
    payload = {"summary": {k: s[k] for k in ("algorithm", "result_mode", "dataset", "dimensions", "random_seed", "execution_time_seconds")}, "evaluation": _metrics_block(result)}
    return json.dumps(to_jsonable(payload), indent=2), safe_filename(f"dimenlab_{s['algorithm']}_{s['dataset'].get('id') or 'dataset'}_metrics") + ".json"


def metrics_csv(result: Any) -> tuple[str, str]:
    result = _require_result(result)
    s = summary(result)
    rows: list[list[Any]] = []
    block = _metrics_block(result)
    if result["algorithm"] == "comparison":
        for method, mm in block.items():
            for k, v in (mm or {}).items():
                rows.append([method, k, "N/A" if v is None else v])
    elif result["algorithm"] == "target_file_size":
        for k, v in (block.get("codec_summary") or {}).items():
            rows.append(["target_file_size", k, "N/A" if v is None else v])
        for k, v in (block.get("metrics") or {}).items():
            rows.append(["codec_quality", k, "N/A" if v is None else v])
    else:
        for k, v in (block.get("metrics") or {}).items():
            if isinstance(v, dict):
                for sk, sv in v.items():
                    rows.append([result["algorithm"], f"{k}.{sk}", "N/A" if sv is None else sv])
            else:
                rows.append([result["algorithm"], k, "N/A" if v is None else v])
        if result["algorithm"] == "image_compression":
            for k, v in (block.get("metrics_display_clipped") or {}).items():
                if k == "label":
                    continue
                rows.append(["image_compression_clipped", k, "N/A" if v is None else v])
            for k, v in (block.get("storage") or {}).items():
                if k in {"note", "formula"}:
                    continue
                rows.append(["image_compression_storage", k, "N/A" if v is None else v])
    return build_csv(["method", "metric", "value"], rows), safe_filename(f"dimenlab_{s['algorithm']}_{s['dataset'].get('id') or 'dataset'}_metrics") + ".csv"


_ALGO_METHODOLOGY = {
    "pca": ("Principal Component Analysis (PCA)", "Centers (and optionally scales) data matrix X, computes orthonormal eigenvectors of the covariance matrix via SVD (Xc = UΣVᵀ), projects z = Xc Vₖ, and reconstructs x̂ = z Vₖᵀ in unscaled space."),
    "tsne": ("t-Distributed Stochastic Neighbor Embedding (t-SNE)", "Matches Gaussian pairwise affinities in high-dimensional space to Student-t affinities in 2D/3D by minimizing KL(P‖Q). Preserves local neighborhoods; global distances and cluster sizes are not metric."),
    "umap": ("Uniform Manifold Approximation and Projection (UMAP)", "Builds a fuzzy simplicial set graph over local neighborhoods and optimizes cross-entropy against a low-dimensional layout graph."),
    "comparison": ("Controlled Multi-Algorithm Comparison", "Runs every selected method on the identical row sample, preprocessing scaler, random seed, and output dimensionality so comparisons stay apples-to-apples."),
    "image_compression": ("Matrix Factorization for Image Compression", "Truncated SVD decomposes each channel as A ≈ UₖΣₖVₖᵀ (no training data required); Fashion-MNIST PCA projects 28×28 grayscale pixels onto a clothing-only fitted basis."),
    "target_file_size": ("Lossy Codec Target-Size Search", "Uses bounded binary search over encoder quality [5, 95] (JPEG 8×8 DCT + Huffman or WebP VP8 + arithmetic coding) with optional user-consented proportional downscaling."),
}


def report_context(result: Any) -> dict[str, Any]:
    result = _require_result(result)
    s = summary(result)
    algo = result["algorithm"]
    title, methodology = _ALGO_METHODOLOGY.get(algo, (algo, ""))
    return {
        "summary": s,
        "metrics": _metrics_block(result),
        "notes": _clean(result.get("notes")) or [],
        "warnings": _clean(result.get("warnings")) or [],
        "interpretation": _clean(result.get("interpretation")),
        "metric_definitions": _clean(result.get("metric_definitions")),
        "previews": _extract_report_previews(result),
        "methodology_title": title,
        "methodology_text": methodology,
        "is_comparison": algo == "comparison",
        "is_image_compression": algo == "image_compression",
        "is_target_file_size": algo == "target_file_size",
    }


BUILDERS = {"embedding_csv": (embedding_csv, "text/csv"), "variance_csv": (variance_csv, "text/csv"), "config_json": (config_json, "application/json"),
            "metrics_json": (metrics_json, "application/json"), "metrics_csv": (metrics_csv, "text/csv")}
