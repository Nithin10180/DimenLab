"""CSV upload preview endpoint.

The uploaded bytes are read into memory, validated, summarised and discarded.
Nothing is written to disk, cached or logged.
"""
from __future__ import annotations

from flask import Blueprint, request

from routes.api import cfg, read_csv_file, svc
from services import datasets
from utils.errors import ApiError
from utils.serialization import ok

bp = Blueprint("uploads", __name__, url_prefix="/api/upload")


@bp.post("/preview")
def preview():
    svc().limiter.check(request.remote_addr or "unknown")
    if request.mimetype != "multipart/form-data":
        raise ApiError("Send the CSV as multipart/form-data with a 'file' part.", code="unsupported_media_type", status=415)
    df = read_csv_file(request.files.get("file"))
    c = cfg()
    report = datasets.inspect_dataframe(df, c)
    warnings = []
    if len(report["numeric_columns"]) < 2:
        warnings.append("Fewer than 2 numeric columns were found; dimensionality reduction needs at least 2 numeric features.")
    if report["total_missing"]:
        warnings.append(f"{report['total_missing']} missing value(s) found; they will be median-imputed per feature.")
    constants = [col["name"] for col in report["column_info"] if col["constant"] and col["numeric"]]
    if constants:
        warnings.append(f"{len(constants)} constant numeric column(s) will be removed: {', '.join(constants[:5])}{'...' if len(constants) > 5 else ''}.")
    inf_total = sum(col["infinite"] for col in report["column_info"])
    if inf_total:
        warnings.append(f"{inf_total} infinite value(s) found; they will be treated as missing and median-imputed.")
    report["limits"] = {"max_rows": c.max_upload_rows, "max_features": c.max_upload_features, "max_bytes": c.max_upload_bytes}
    report["privacy_notice"] = "Do not upload confidential or personally identifiable data. Files are processed in memory and are not stored or logged."
    return ok(report, {"mode": "live"}, warnings)
