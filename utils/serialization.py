"""JSON response envelope and safe CSV helpers.

Every API response uses the same envelope::

    {"success": bool, "data": ..., "metadata": {...}, "warnings": [...], "error": null | {...}}

NumPy values are converted and non-finite floats become ``null`` so responses
are always strictly valid JSON (Python's ``json`` would otherwise emit ``NaN``).
"""
from __future__ import annotations

import csv
import io
import json
import math
import re
import uuid
from datetime import datetime, timezone
from typing import Any, Iterable, Sequence

import numpy as np
from flask import Response, request

_NUMERIC_TEXT = re.compile(r"^-?\d+(\.\d+)?([eE][-+]?\d+)?$")
_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def new_request_id() -> str:
    return uuid.uuid4().hex[:12]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def to_jsonable(obj: Any) -> Any:
    """Recursively convert NumPy / pandas scalars and arrays to plain JSON types."""
    if obj is None or isinstance(obj, (str, bool)):
        return obj
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        return f if math.isfinite(f) else None
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [to_jsonable(v) for v in obj]
    return str(obj)


def round_list(arr: np.ndarray | Sequence[float], decimals: int = 4) -> list:
    """Round to keep payloads small (embeddings do not need 17 significant digits)."""
    return np.round(np.asarray(arr, dtype=np.float64), decimals).tolist()


def _json_response(payload: dict, status: int) -> Response:
    body = json.dumps(to_jsonable(payload), allow_nan=False, separators=(",", ":"))
    resp = Response(body, status=status, mimetype="application/json")
    resp.headers["Cache-Control"] = "no-store"
    return resp


def ok(data: Any, metadata: dict | None = None, warnings: Iterable[str] | None = None, status: int = 200) -> Response:
    meta = {"request_id": getattr(request, "request_id", None), "generated_utc": utc_now()}
    meta.update(metadata or {})
    return _json_response({"success": True, "data": data, "metadata": meta, "warnings": list(warnings or []), "error": None}, status)


def fail(code: str, message: str, status: int, field: str | None = None, details: Any = None,
         headers: dict[str, str] | None = None) -> Response:
    payload = {
        "success": False, "data": None,
        "metadata": {"request_id": getattr(request, "request_id", None), "generated_utc": utc_now()},
        "warnings": [],
        "error": {"code": code, "message": message, "field": field, "details": details},
    }
    resp = _json_response(payload, status)
    for key, value in (headers or {}).items():
        resp.headers[key] = value
    return resp


# ------------------------------------------------------------------- CSV safety
def safe_csv_cell(value: Any) -> Any:
    """Neutralise spreadsheet formula injection (CSV injection / OWASP).

    Strings that begin with ``= + - @`` (or tab / CR) would be executed as
    formulas by Excel/Sheets, so they are prefixed with a single quote.
    Plain numbers stored as text (e.g. the label ``"-1"``) are left untouched.
    Real numeric values (floats/ints) are never strings and need no escaping.
    """
    if isinstance(value, str):
        if value.startswith(_FORMULA_PREFIXES) and not _NUMERIC_TEXT.match(value):
            return "'" + value
        return value
    if isinstance(value, (float, np.floating)):
        f = float(value)
        return "" if not math.isfinite(f) else repr(f)
    return value


def build_csv(header: Sequence[str], rows: Iterable[Sequence[Any]]) -> str:
    """Serialise rows to CSV text with formula-injection protection on headers and cells."""
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow([safe_csv_cell(str(h)) for h in header])
    for row in rows:
        writer.writerow([safe_csv_cell(v) for v in row])
    return buf.getvalue()


def safe_filename(name: str, default: str = "dimenlab_export") -> str:
    """Restrict download names to a conservative character set."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._")
    return cleaned[:80] or default
