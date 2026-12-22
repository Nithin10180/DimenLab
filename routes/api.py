"""REST API blueprint. Thin layer: parse -> validate -> call a service -> envelope.

Built-in datasets are requested with JSON (``{"dataset": "iris", ...}``). Custom
CSVs use ``multipart/form-data`` with a ``file`` part and a ``params`` part
(a JSON object that also contains ``"dataset": "custom"``). The server keeps no
session: the browser re-sends the file with each run, and the bytes are
processed in memory and discarded.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict
from types import SimpleNamespace
from typing import Any, Callable

from flask import Blueprint, Response, current_app, render_template, request, stream_with_context
from werkzeug.datastructures import FileStorage
from werkzeug.utils import secure_filename

from config import APP_VERSION, Config
from services import comparison, datasets, demos, exports, image_compression, image_restoration, image_studio_ext, pca_service, reconstruction, tsne_service, umap_service
from utils.download_zip import build_zip_bytes
from utils.errors import ApiError, UnsupportedMediaError, ValidationError
from utils.serialization import fail, ok
from utils.validators import get_bool, get_choice, get_dataset_id, get_float, get_int, get_int_list, validate_csv_upload

bp = Blueprint("api", __name__, url_prefix="/api")


def svc() -> SimpleNamespace:
    return current_app.extensions["dimenlab"]


def cfg() -> Config:
    return svc().cfg


def _throttle() -> None:
    svc().limiter.check(request.remote_addr or "unknown")


def read_params() -> tuple[dict, FileStorage | None]:
    """Parse a JSON body or a multipart request (``params`` JSON field + optional ``file``)."""
    mimetype = request.mimetype
    if mimetype == "application/json":
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            raise ApiError("Request body must be a JSON object.", code="invalid_json", status=400)
        return data, None
    if mimetype == "multipart/form-data":
        raw = request.form.get("params", "{}")
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            raise ApiError("The 'params' field must contain valid JSON.", code="invalid_json", status=400) from None
        if not isinstance(data, dict):
            raise ApiError("The 'params' field must be a JSON object.", code="invalid_json", status=400)
        return data, request.files.get("file")
    raise UnsupportedMediaError("Send application/json or multipart/form-data.", code="unsupported_media_type")


def read_csv_file(file: FileStorage | None) -> Any:
    if file is None or not file.filename:
        raise ValidationError("A CSV file is required for dataset 'custom'.", field="file", code="missing_file")
    raw = file.stream.read(cfg().max_upload_bytes + 1)               # bounded read; never written to disk
    return validate_csv_upload(file.filename, raw, cfg())


def resolve_dataset(params: dict, file: FileStorage | None, split: str = "fit") -> tuple[datasets.Dataset, list[str], bool]:
    """Return ``(dataset, warnings, is_builtin)`` for a request."""
    ds_id = get_dataset_id(params, datasets.BUILTIN_IDS, allow_custom=True)
    if ds_id == "custom":
        df = read_csv_file(file)
        ds, warns = datasets.build_custom_dataset(df, params, cfg())
        return ds, warns, False
    return datasets.load_dataset(ds_id, cfg(), split), [], True


def _compute(kind: str, parse: Callable, run: Callable, split: str = "fit") -> Response:
    """Shared flow for all expensive endpoints (throttle -> validate -> cache -> single compute slot)."""
    _throttle()
    params, file = read_params()
    parsed = parse(params, cfg())
    ds, warnings, builtin = resolve_dataset(params, file, split)
    started = time.perf_counter()
    key = svc().cache.make_key(kind, ds.id, asdict(parsed), cfg().profile) if builtin else None
    cached = svc().cache.get(key) if key else None
    cache_hit = cached is not None
    if cache_hit:
        data, run_warnings = cached
    else:
        with svc().slot.acquire():                                   # raises BusyError -> 503 if occupied
            data, run_warnings = run(ds, parsed, cfg())
        if key:
            svc().cache.set(key, (data, run_warnings))
    meta = {"mode": "live", "cache_hit": cache_hit, "elapsed_seconds": round(time.perf_counter() - started, 4), "config": asdict(parsed),
            "custom_dataset": not builtin}
    if file is not None and not builtin:
        meta["filename"] = secure_filename(file.filename or "")[:80]
    return ok(data, meta, warnings + run_warnings)


# ------------------------------------------------------------------ read-only
@bp.get("/health")
def health() -> Response:
    c = cfg()
    return ok({"status": "ok", "version": APP_VERSION, "profile": c.profile, "umap_available": umap_service.is_available(),
               "fashion_sample_available": datasets.fashion_available(c), "compute_busy": svc().slot.is_busy()})


@bp.get("/limits")
def limits() -> Response:
    return ok({**cfg().public_limits(), "umap_available": umap_service.is_available()})


@bp.get("/datasets")
def list_datasets() -> Response:
    return ok({"datasets": datasets.list_datasets(cfg())})


def _view_args() -> tuple[int, int, list[int] | None, str]:
    q = request.args
    return (get_int(q, "sample", 500, 10, 5000), get_int(q, "seed", 42, 0, 2**31 - 1), get_int_list(q, "classes", 0, 99),
            q.get("split", "all"))


@bp.get("/datasets/<dataset_id>/summary")
def dataset_summary(dataset_id: str) -> Response:
    n, seed, classes, split = _view_args()
    ds = datasets.load_dataset(dataset_id, cfg(), split)
    key = svc().cache.make_key("summary", dataset_id, n, seed, classes, split)
    data, hit = svc().cache.get_or_compute(key, lambda: datasets.dataset_summary(ds, cfg(), n=n, seed=seed, classes=classes))
    return ok(data, {"mode": "live", "cache_hit": hit})


@bp.get("/datasets/<dataset_id>/preview")
def dataset_preview(dataset_id: str) -> Response:
    n, seed, classes, split = _view_args()
    n = min(n, 50)
    ds = datasets.load_dataset(dataset_id, cfg(), split)
    return ok(datasets.dataset_preview(ds, n, seed, classes))


@bp.get("/datasets/<dataset_id>/rows/<row_id>")
def dataset_row(dataset_id: str, row_id: str) -> Response:
    if dataset_id not in datasets.REGISTRY:
        raise ApiError("Unknown dataset.", code="unknown_dataset", status=404)
    return ok(datasets.row_detail_for(cfg(), dataset_id, row_id))


@bp.get("/demo/<demo_id>")
def demo(demo_id: str) -> Response:
    data = demos.load_demo(cfg(), demo_id)
    return ok(data, {"mode": "precomputed"})


# --------------------------------------------------------------------- compute
@bp.post("/reduce/pca")
def reduce_pca() -> Response:
    return _compute("pca", pca_service.parse_pca_params, pca_service.run_pca)


@bp.post("/reduce/tsne")
def reduce_tsne() -> Response:
    return _compute("tsne", tsne_service.parse_tsne_params, tsne_service.run_tsne)


@bp.post("/reduce/umap")
def reduce_umap() -> Response:
    if not umap_service.is_available():                              # clear message before any other work
        raise ApiError(umap_service.INSTALL_HINT, code="umap_not_installed", status=501)
    return _compute("umap", umap_service.parse_umap_params, umap_service.run_umap)


@bp.post("/compare")
def compare() -> Response:
    return _compute("compare", comparison.parse_compare_params, comparison.run_comparison)


@bp.post("/reconstruct")
def reconstruct() -> Response:
    """Cheap (one image, precomputed model): uses the generous 'light' limiter and no compute slot."""
    svc().light_limiter.check(request.remote_addr or "unknown")
    params, _ = read_params()
    split = params.get("split", "heldout")
    cls = params.get("class")
    k = get_int(params, "n_components", 50, 1, 4096)
    index = get_int(params, "index", 0, 0, 10**7)
    if cls is not None:
        cls = get_int(params, "class", None, 0, 9)
    gallery_ks = get_int_list(params, "gallery_ks", 1, 4096, max_len=12)
    data = reconstruction.reconstruct_image(cfg(), split=split, cls=cls, index=index, k=k, gallery_ks=gallery_ks)
    return ok(data, {"mode": "precomputed-model"})


# ------------------------------------------------------------------ image studio
def _read_image_input() -> tuple[str, bytes, dict[str, Any], bool]:
    """Read multipart upload or JSON/form ``sample_id`` without writing to disk or logging user content."""
    c = cfg()
    mimetype = request.mimetype
    if mimetype == "multipart/form-data":
        params: dict[str, Any] = dict(request.form)
        raw_json = params.pop("params", None)
        if raw_json is not None:
            try:
                parsed_json = json.loads(raw_json)
            except json.JSONDecodeError:
                raise ApiError("The 'params' field must contain valid JSON.", code="invalid_json", status=400) from None
            if not isinstance(parsed_json, dict):
                raise ApiError("The 'params' field must be a JSON object.", code="invalid_json", status=400)
            params = {**parsed_json, **params}
        file = request.files.get("file")
        if file is not None and file.filename:
            raw = file.stream.read(c.max_image_upload_bytes + 1)
            return file.filename, raw, params, False
        sample_id = params.get("sample_id")
        if sample_id:
            fname, raw, _meta = image_compression.load_sample_bytes(c, str(sample_id))
            return fname, raw, params, True
        raise ValidationError("Upload an image file or choose a sample photograph.", field="file", code="missing_file")
    if mimetype == "application/json":
        params = request.get_json(silent=True)
        if not isinstance(params, dict):
            raise ApiError("Request body must be a JSON object.", code="invalid_json", status=400)
        sample_id = params.get("sample_id")
        if not sample_id:
            raise ValidationError("Provide 'sample_id' for JSON requests or upload a file via multipart/form-data.", field="file", code="missing_file")
        fname, raw, _meta = image_compression.load_sample_bytes(c, str(sample_id))
        return fname, raw, params, True
    raise UnsupportedMediaError("Send multipart/form-data with an image file or application/json with a sample_id.", code="unsupported_media_type")


@bp.get("/images/samples")
def image_samples() -> Response:
    return ok({"samples": image_compression.list_samples(cfg())})


@bp.post("/images/compress")
def compress_image_endpoint() -> Response:
    """Live SVD compression or Fashion-MNIST PCA reconstruction (never cached or logged)."""
    _throttle()
    filename, raw, params, is_sample = _read_image_input()
    c = cfg()
    parsed = image_compression.parse_compression_params(params, c)
    started = time.perf_counter()
    with svc().slot.acquire():
        data, run_warnings = image_compression.compress_image(filename, raw, parsed, c)
    meta = {
        "mode": "live",
        "cache_hit": False,
        "elapsed_seconds": round(time.perf_counter() - started, 4),
        "is_sample": is_sample,
        "config": asdict(parsed),
    }
    return ok(data, meta, run_warnings)


@bp.post("/images/compress/export-npz")
def compress_image_export_npz() -> Response:
    """Download the pickle-free ``.npz`` low-rank representation (SVD factors or PCA latent code)."""
    _throttle()
    filename, raw, params, _is_sample = _read_image_input()
    c = cfg()
    parsed = image_compression.parse_compression_params(params, c)
    with svc().slot.acquire():
        payload, out_name = image_compression.export_compressed_npz(filename, raw, parsed, c)
    resp = Response(payload, mimetype="application/octet-stream")
    resp.headers["Content-Disposition"] = f'attachment; filename="{out_name}"'
    resp.headers["Cache-Control"] = "no-store"
    resp.headers["X-Content-Type-Options"] = "nosniff"
    return resp


@bp.post("/images/compare-ranks")
def compare_ranks_endpoint() -> Response:
    """Run SVD once and evaluate multiple valid ranks for gallery + curves (never cached or logged)."""
    _throttle()
    filename, raw, params, is_sample = _read_image_input()
    c = cfg()
    started = time.perf_counter()
    with svc().slot.acquire():
        data, run_warnings = image_studio_ext.compare_image_ranks(filename, raw, c, params.get("ranks"))
    meta = {
        "mode": "live",
        "cache_hit": False,
        "elapsed_seconds": round(time.perf_counter() - started, 4),
        "is_sample": is_sample,
    }
    return ok(data, meta, run_warnings)


@bp.post("/images/compare-pca-svd")
def compare_pca_svd_endpoint() -> Response:
    """Compare Fashion-MNIST PCA vs exact SVD on identical 28x28 grayscale pixels."""
    _throttle()
    filename, raw, params, is_sample = _read_image_input()
    c = cfg()
    k_pca = get_int(params, "k_pca", 50, 1, 200)
    r_svd = get_int(params, "r_svd", 5, 1, 28)
    aspect_pad = get_bool(params, "aspect_pad", False)
    invert = get_bool(params, "invert", False)
    started = time.perf_counter()
    with svc().slot.acquire():
        data, run_warnings = image_studio_ext.compare_pca_and_svd(
            filename, raw, c, k_pca=k_pca, r_svd=r_svd, aspect_pad=aspect_pad, invert=invert
        )
    meta = {
        "mode": "live",
        "cache_hit": False,
        "elapsed_seconds": round(time.perf_counter() - started, 4),
        "is_sample": is_sample,
    }
    return ok(data, meta, run_warnings)


@bp.post("/images/target-size")
def target_size_endpoint() -> Response:
    """Compress an uploaded image to a target JPEG or WebP file size via bounded quality search."""
    _throttle()
    filename, raw, params, is_sample = _read_image_input()
    c = cfg()
    parsed = image_studio_ext.parse_target_size_params(params)
    started = time.perf_counter()
    with svc().slot.acquire():
        data, run_warnings = image_studio_ext.compress_to_target_size(
            filename, raw, c,
            target_bytes=parsed["target_bytes"],
            output_format=parsed["output_format"],
            allow_resize=parsed["allow_resize"],
        )
    meta = {
        "mode": "live",
        "cache_hit": False,
        "elapsed_seconds": round(time.perf_counter() - started, 4),
        "is_sample": is_sample,
        "config": parsed,
    }
    return ok(data, meta, run_warnings)


@bp.post("/images/utility")
def image_utility_endpoint() -> Response:
    """Format conversion, grayscale, resize, EXIF orientation and metadata stripping."""
    _throttle()
    filename, raw, params, is_sample = _read_image_input()
    c = cfg()
    parsed = image_studio_ext.parse_utility_params(params, c)
    started = time.perf_counter()
    with svc().slot.acquire():
        data, run_warnings = image_studio_ext.apply_image_utility(filename, raw, c, parsed)
    meta = {
        "mode": "live",
        "cache_hit": False,
        "elapsed_seconds": round(time.perf_counter() - started, 4),
        "is_sample": is_sample,
        "config": parsed,
    }
    return ok(data, meta, run_warnings)


# ------------------------------------------------------------------ restoration (v3.0.0)
@bp.get("/restore/capabilities")
def restore_capabilities() -> Response:
    return ok(image_restoration.capabilities(cfg()))


@bp.post("/restore/analyze")
def restore_analyze_endpoint() -> Response:
    """Compute genuine no-reference diagnostics & conservative auto-enhance plan (never stored/logged)."""
    _throttle()
    filename, raw, _params, is_sample = _read_image_input()
    c = cfg()
    started = time.perf_counter()
    with svc().slot.acquire():
        data, run_warnings = image_restoration.analyze_upload(filename, raw, c)
    return ok(data, {"mode": "live", "cache_hit": False, "elapsed_seconds": round(time.perf_counter() - started, 4), "is_sample": is_sample}, run_warnings)


@bp.post("/restore/apply")
def restore_apply_endpoint() -> Response:
    """Apply a bounded restoration/enhancement/upscale pipeline (never cached, logged, or spooled to disk)."""
    _throttle()
    filename, raw, params, is_sample = _read_image_input()
    c = cfg()
    pipeline = params.get("pipeline")
    if isinstance(pipeline, str):
        try:
            pipeline = json.loads(pipeline)
        except json.JSONDecodeError:
            raise ApiError("'pipeline' must be a valid JSON array.", code="invalid_json", status=400) from None
    auto = get_bool(params, "auto", False)
    out_fmt = get_choice(params, "output_format", "png", image_restoration.OUTPUT_FORMATS)
    quality = get_int(params, "quality", 92, 10, 100)
    started = time.perf_counter()
    with svc().slot.acquire():
        data, run_warnings = image_restoration.run_restoration(
            filename, raw, c, pipeline=pipeline, auto=auto, output_format=out_fmt, quality=quality
        )
    meta = {
        "mode": "live",
        "cache_hit": False,
        "elapsed_seconds": round(time.perf_counter() - started, 4),
        "is_sample": is_sample,
        "auto": auto,
        "output_format": out_fmt,
    }
    return ok(data, meta, run_warnings)


@bp.post("/restore/clarity")
def restore_clarity_endpoint() -> Response:
    """One-click subject-masked, anti-halo Restore Clarity (natural / balanced / strong / optional ai)."""
    _throttle()
    filename, raw, params, is_sample = _read_image_input()
    c = cfg()
    mode = get_choice(params, "mode", "natural", image_restoration.CLARITY_MODES)
    out_fmt = get_choice(params, "output_format", "png", image_restoration.OUTPUT_FORMATS)
    quality = get_int(params, "quality", 92, 10, 100)
    started = time.perf_counter()
    with svc().slot.acquire():
        data, run_warnings = image_restoration.run_restoration(
            filename, raw, c, pipeline=[{"op": "clarity", "mode": mode}], output_format=out_fmt, quality=quality
        )
    meta = {
        "mode": "live",
        "cache_hit": False,
        "elapsed_seconds": round(time.perf_counter() - started, 4),
        "is_sample": is_sample,
        "clarity_mode": mode,
        "output_format": out_fmt,
    }
    return ok(data, meta, run_warnings)


@bp.post("/restore/auto")
def restore_auto_endpoint() -> Response:
    """One-click conservative rule-based Auto Enhance."""
    _throttle()
    filename, raw, params, is_sample = _read_image_input()
    c = cfg()
    out_fmt = get_choice(params, "output_format", "png", image_restoration.OUTPUT_FORMATS)
    quality = get_int(params, "quality", 92, 10, 100)
    started = time.perf_counter()
    with svc().slot.acquire():
        data, run_warnings = image_restoration.run_restoration(
            filename, raw, c, auto=True, output_format=out_fmt, quality=quality
        )
    meta = {
        "mode": "live",
        "cache_hit": False,
        "elapsed_seconds": round(time.perf_counter() - started, 4),
        "is_sample": is_sample,
        "auto": True,
        "output_format": out_fmt,
    }
    return ok(data, meta, run_warnings)


@bp.post("/restore/demo")
def restore_demo_endpoint() -> Response:
    """Synthetic degradation demo: clean sample -> blur/noise -> restore -> full-reference MSE/PSNR/SSIM."""
    _throttle()
    params = request.get_json(silent=True)
    if not isinstance(params, dict):
        raise ApiError("Request body must be a JSON object.", code="invalid_json", status=400)
    c = cfg()
    sample_id = str(params.get("sample_id") or "cat")
    blur_type = get_choice(params, "blur_type", "gaussian", image_restoration.BLUR_TYPES)
    blur_radius = get_float(params, "blur_radius", 1.6, 0.5, 4.0)
    motion_length = get_int(params, "motion_length", 11, 3, 25)
    motion_angle = get_float(params, "motion_angle", 0.0, 0.0, 180.0)
    noise_sigma = get_float(params, "noise_sigma", 0.01, 0.0, 0.08)
    restore_method = get_choice(params, "restore_method", "wiener", image_restoration.DEBLUR_METHODS)
    regularization = get_float(params, "regularization", 0.02, 0.0005, 0.5)
    iterations = get_int(params, "iterations", 12, 1, c.max_restore_iterations)
    started = time.perf_counter()
    with svc().slot.acquire():
        data = image_restoration.run_synthetic_restoration_demo(
            sample_id,
            c,
            blur_type=blur_type,
            blur_radius=blur_radius,
            motion_length=motion_length,
            motion_angle=motion_angle,
            noise_sigma=noise_sigma,
            restore_method=restore_method,
            regularization=regularization,
            iterations=iterations,
        )
    return ok(data, {"mode": "live", "cache_hit": False, "elapsed_seconds": round(time.perf_counter() - started, 4)})


# ------------------------------------------------------------------------ other
@bp.post("/export/zip")
def export_zip_endpoint() -> Response:
    """Assemble validated in-memory outputs into a downloadable ZIP archive."""
    _throttle()
    params = request.get_json(silent=True)
    if not isinstance(params, dict):
        raise ApiError("Request body must be a JSON object.", code="invalid_json", status=400)
    archive_name = str(params.get("archive_name") or "DimenLab_Results")
    payload, out_name = build_zip_bytes(params.get("files"), archive_name=archive_name)
    resp = Response(payload, mimetype="application/zip")
    resp.headers["Content-Disposition"] = f'attachment; filename="{out_name}"'
    resp.headers["Cache-Control"] = "no-store"
    resp.headers["X-Content-Type-Options"] = "nosniff"
    return resp


@bp.post("/export/pca_full_csv")
def export_pca_full_csv() -> Response:
    """Stream all K transformed PCA components (e.g. all 120 PCs) without echoing large matrices via JSON."""
    _throttle()
    params, file = read_params()
    c = cfg()
    parsed = pca_service.parse_pca_params(params, c)
    ds, _warnings, _builtin = resolve_dataset(params, file, "fit")
    with svc().slot.acquire():
        Z_k, row_ids, labels, class_names, filename = pca_service.compute_full_pca_export(ds, parsed, c)
    resp = Response(stream_with_context(pca_service.iter_full_pca_csv(Z_k, row_ids, labels, class_names)), mimetype="text/csv")
    resp.headers["Content-Disposition"] = f'attachment; filename="{filename}"'
    resp.headers["Cache-Control"] = "no-store"
    resp.headers["X-Content-Type-Options"] = "nosniff"
    return resp


@bp.post("/export/<kind>")
def export(kind: str) -> Response:
    _throttle()
    if kind == "report":
        payload = request.form.get("payload") if request.mimetype == "application/x-www-form-urlencoded" else None
        try:
            result = json.loads(payload) if payload else (request.get_json(silent=True) or {}).get("result")
        except json.JSONDecodeError:
            raise ApiError("payload must be valid JSON.", code="invalid_json", status=400) from None
        html = render_template("report.html", **exports.report_context(result))
        resp = Response(html, mimetype="text/html")
        resp.headers["Cache-Control"] = "no-store"
        return resp
    if kind not in exports.BUILDERS:
        raise ApiError(f"Unknown export '{kind}'. Available: {', '.join([*exports.BUILDERS, 'report'])}.", code="unknown_export", status=404)
    params, _ = read_params()
    builder, mimetype = exports.BUILDERS[kind]
    body, filename = builder(params.get("result"))
    resp = Response(body, mimetype=mimetype)
    resp.headers["Content-Disposition"] = f'attachment; filename="{filename}"'
    resp.headers["Cache-Control"] = "no-store"
    resp.headers["X-Content-Type-Options"] = "nosniff"
    return resp
