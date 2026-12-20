"""Tiny gzip middleware (no extra dependency).

Why: the vendored Plotly bundle is 4.8 MB and demo JSON is 100-200 KB; gzip cuts
transfer by roughly 70-80 %. Compressed static files are cached in memory by
(path, mtime) so the large bundle is compressed once per process, not per request.
"""
from __future__ import annotations

import gzip
import threading

from flask import Flask, Response, request

COMPRESSIBLE = ("text/", "application/json", "application/javascript", "text/javascript", "image/svg+xml")
MIN_BYTES = 1024
_static_cache: dict[tuple[str, int], bytes] = {}
_lock = threading.Lock()


def register_compression(app: Flask) -> None:
    @app.after_request
    def _gzip(resp: Response) -> Response:
        if (resp.status_code != 200 or "gzip" not in request.headers.get("Accept-Encoding", "").lower()
                or resp.headers.get("Content-Encoding") or not (resp.mimetype or "").startswith(COMPRESSIBLE)):
            return resp
        resp.headers.add("Vary", "Accept-Encoding")
        is_static = request.path.startswith("/static/")
        if is_static:
            resp.direct_passthrough = False
            mtime = int(float(resp.last_modified.timestamp())) if resp.last_modified else 0
            key = (request.path, mtime)
            with _lock:
                body = _static_cache.get(key)
            if body is None:
                raw = resp.get_data()
                body = gzip.compress(raw, compresslevel=6) if len(raw) >= MIN_BYTES else b""
                with _lock:
                    if len(_static_cache) > 24:
                        _static_cache.clear()
                    _static_cache[key] = body
            if not body:
                return resp
        else:
            if resp.direct_passthrough or resp.is_streamed:
                return resp
            raw = resp.get_data()
            if len(raw) < MIN_BYTES:
                return resp
            body = gzip.compress(raw, compresslevel=5)
        resp.set_data(body)
        resp.headers["Content-Encoding"] = "gzip"
        resp.headers["Content-Length"] = str(len(body))
        resp.headers.pop("ETag", None)
        return resp
