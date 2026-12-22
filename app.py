"""Flask application factory for DimenLab."""
# BLAS/OpenMP thread caps must be set BEFORE NumPy is imported anywhere, otherwise they are ignored.
import os

_THREADS = os.environ.get("DIMENLAB_CPU_THREADS", "1")
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, _THREADS)

import io
import logging
import time
from types import SimpleNamespace

from flask import Flask, g, render_template, request
from flask.wrappers import Request
from werkzeug.exceptions import HTTPException
from werkzeug.middleware.proxy_fix import ProxyFix

from config import APP_VERSION, Config
from services import datasets as dataset_service, umap_service
from utils.cache import BoundedCache
from utils.compression import register_compression
from utils.errors import ApiError
from utils.limits import ComputeSlot, RateLimiter
from utils.serialization import fail, new_request_id

log = logging.getLogger("dimenlab")

NAV_GROUPS = [
    {"id": "top", "label": None, "items": [
        {"id": "home", "href": "/", "label": "Dashboard", "icon": "home"},
    ]},
    {"id": "ml", "label": "Machine Learning Labs", "items": [
        {"id": "datasets", "href": "/datasets", "label": "Dataset Explorer", "icon": "database"},
        {"id": "pca", "href": "/pca", "label": "PCA", "icon": "layers"},
        {"id": "tsne", "href": "/tsne", "label": "t-SNE", "icon": "scatter"},
        {"id": "umap", "href": "/umap", "label": "UMAP", "icon": "network", "badge": "optional"},
        {"id": "comparison", "href": "/comparison", "label": "Algorithm Comparison", "icon": "columns"},
        {"id": "custom", "href": "/custom", "label": "Custom Dataset", "icon": "upload"},
    ]},
    {"id": "image", "label": "Image Studio", "items": [
        {"id": "image_compression", "href": "/image-compression", "label": "Image Compression", "icon": "sliders"},
        {"id": "image_restoration", "href": "/image-restoration", "label": "Image Restoration", "icon": "wand"},
        {"id": "image_enhancement", "href": "/image-enhancement", "label": "Image Enhancement", "icon": "sparkles"},
        {"id": "image_upscaling", "href": "/image-upscaling", "label": "Image Upscaling", "icon": "zoom"},
        {"id": "image_utilities", "href": "/image-utilities", "label": "Image Utilities", "icon": "file"},
        {"id": "reconstruction", "href": "/reconstruction", "label": "Image Reconstruction", "icon": "image"},
    ]},
    {"id": "exp", "label": "Experiments", "items": [
        {"id": "experiments", "href": "/experiments", "label": "History & Reports", "icon": "history"},
    ]},
    {"id": "learn_g", "label": "Learn", "items": [
        {"id": "learn", "href": "/learn", "label": "Interactive Math", "icon": "book"},
        {"id": "about", "href": "/about", "label": "About", "icon": "info"},
    ]},
]
NAV = [item for grp in NAV_GROUPS for item in grp["items"]]

CSP = ("default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; font-src 'self'; "
       "connect-src 'self'; object-src 'none'; base-uri 'self'; form-action 'self'; frame-ancestors 'none'")


def _setup_logging(cfg: Config) -> None:
    logging.basicConfig(level=cfg.log_level, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    logging.getLogger("werkzeug").setLevel(logging.WARNING if cfg.env == "production" else logging.INFO)
    # Pillow logs raw EXIF/TIFF tag values at DEBUG level; clamp it so uploaded image metadata is never logged.
    logging.getLogger("PIL").setLevel(logging.WARNING)


class InMemoryRequest(Request):
    """Force multipart file uploads into RAM (``io.BytesIO``) instead of Werkzeug's 500 KB temp-file spool.

    Total request bytes stay strictly bounded by Flask's ``MAX_CONTENT_LENGTH`` and ``max_form_parts``,
    making the privacy promise ("uploaded files are never written to disk") actually true for every upload.
    """

    max_form_parts = 32
    max_form_memory_size = 4 * 1024 * 1024

    def _get_file_stream(self, total_content_length, content_type, filename=None, content_length=None):
        return io.BytesIO()


def create_app(config: Config | None = None) -> Flask:
    cfg = config or Config.from_env()
    _setup_logging(cfg)
    app = Flask(__name__, static_folder="static", template_folder="templates")
    app.request_class = InMemoryRequest
    app.config.update(MAX_CONTENT_LENGTH=cfg.max_content_length, SEND_FILE_MAX_AGE_DEFAULT=3600, JSON_AS_ASCII=False)
    app.json.sort_keys = False
    if cfg.trust_proxy:   # Render terminates TLS and forwards client IP/proto in X-Forwarded-* headers
        app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1, x_host=1)  # type: ignore[method-assign]

    app.extensions["dimenlab"] = SimpleNamespace(
        cfg=cfg, slot=ComputeSlot(cfg.cpu_threads), limiter=RateLimiter(cfg.rate_limit_per_minute), cache=BoundedCache(cfg.cache_max_entries),
        light_limiter=RateLimiter(cfg.light_rate_limit_per_minute))

    from routes.api import bp as api_bp
    from routes.pages import bp as pages_bp
    from routes.uploads import bp as uploads_bp
    for bp in (pages_bp, api_bp, uploads_bp):
        app.register_blueprint(bp)

    @app.context_processor
    def inject_globals():
        return {"nav": NAV, "nav_groups": NAV_GROUPS, "app_version": APP_VERSION,
                "app_config": {**cfg.public_limits(), "umap_available": umap_service.is_available()},
                "dataset_options": [(k, v["name"]) for k, v in dataset_service.REGISTRY.items()]}

    @app.before_request
    def _start():
        g.start = time.perf_counter()
        request.request_id = new_request_id()  # type: ignore[attr-defined]

    register_compression(app)

    @app.after_request
    def _secure(resp):
        resp.headers.setdefault("Content-Security-Policy", CSP)
        resp.headers.setdefault("X-Content-Type-Options", "nosniff")
        resp.headers.setdefault("X-Frame-Options", "DENY")
        resp.headers.setdefault("Referrer-Policy", "no-referrer")
        resp.headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
        resp.headers.setdefault("Cross-Origin-Opener-Policy", "same-origin")
        if request.is_secure:
            resp.headers.setdefault("Strict-Transport-Security", "max-age=31536000")
        if request.path.startswith("/api/"):
            resp.headers["Cache-Control"] = "no-store"
        # Log method, path, status and timing only - never request bodies, files or parameters.
        if not request.path.startswith("/static/") and request.path != "/api/health":
            log.info("%s %s -> %s in %.0f ms [%s]", request.method, request.path, resp.status_code,
                     (time.perf_counter() - getattr(g, "start", time.perf_counter())) * 1000, getattr(request, "request_id", "-"))
        return resp

    def wants_json() -> bool:
        return request.path.startswith("/api/")

    @app.errorhandler(ApiError)
    def _api_error(exc: ApiError):
        headers = {}
        if exc.status == 503:
            headers["Retry-After"] = "5"
        if exc.status == 429 and isinstance(exc.details, dict):
            headers["Retry-After"] = str(exc.details.get("retry_after", 30))
        return fail(exc.code, exc.message, exc.status, exc.field, exc.details, headers)

    @app.errorhandler(HTTPException)
    def _http_error(exc: HTTPException):
        status = exc.code or 500
        message = {413: f"The request is too large (limits: {cfg.max_upload_bytes / 1048576:.1f} MB for CSV, {cfg.max_image_upload_bytes / 1048576:.1f} MB for images).",
                   404: "That page or endpoint does not exist.", 405: "That method is not allowed here."}.get(status, exc.name)
        if wants_json():
            return fail("payload_too_large" if status == 413 else f"http_{status}", message, status)
        template = "errors/404.html" if status == 404 else "errors/generic.html"
        return render_template(template, status=status, message=message), status

    @app.errorhandler(Exception)
    def _unexpected(exc: Exception):
        # Full traceback goes to server logs only. Uploaded data is never included in what we log.
        log.error("Unhandled %s on %s [%s]", type(exc).__name__, request.path, getattr(request, "request_id", "-"), exc_info=cfg.debug or None)
        if not cfg.debug:
            log.debug("traceback suppressed in production", exc_info=True)
        if wants_json():
            return fail("internal_error", "Something went wrong on the server. Please try again; if it persists, reduce the sample size.", 500)
        return render_template("errors/500.html"), 500

    return app
