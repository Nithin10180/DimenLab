"""Safe in-memory ZIP archive builder for DimenLab universal downloads."""
from __future__ import annotations

import base64
import io
import re
import zipfile
from typing import Any

from utils.errors import PayloadTooLargeError, ValidationError
from utils.serialization import safe_filename

MAX_ZIP_FILES = 32
MAX_ZIP_TOTAL_BYTES = 12 * 1024 * 1024
_SAFE_URI_RE = re.compile(r"^data:(image/(?:png|jpeg|webp)|text/(?:plain|csv|html)|application/(?:json|octet-stream));base64,([A-Za-z0-9+/=]+)$")


def _unique_name(name: str, used: set[str]) -> str:
    raw = str(name or "output.bin")
    if "." in raw:
        stem, ext = raw.rsplit(".", 1)
        clean_ext = re.sub(r"[^a-zA-Z0-9]", "", ext)[:10].lower()
    else:
        stem, clean_ext = raw, "bin"
    clean_stem = safe_filename(stem)[:90] or "output"
    cand = f"{clean_stem}.{clean_ext}" if clean_ext else clean_stem
    n = 2
    while cand.lower() in used:
        cand = f"{clean_stem}_{n}.{clean_ext}" if clean_ext else f"{clean_stem}_{n}"
        n += 1
    used.add(cand.lower())
    return cand


def build_zip_bytes(items: Any, archive_name: str = "DimenLab_Results") -> tuple[bytes, str]:
    """Assemble validated in-memory bytes/data-URIs/UTF-8 text into a deflated ZIP archive."""
    if not isinstance(items, list) or not items:
        raise ValidationError("Provide a non-empty list of files to package.", field="files", code="empty_zip")
    if len(items) > MAX_ZIP_FILES:
        raise ValidationError(f"ZIP exports support at most {MAX_ZIP_FILES} files per archive.", field="files", code="too_many_files")

    buf = io.BytesIO()
    used: set[str] = set()
    total = 0
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for idx, item in enumerate(items):
            if not isinstance(item, dict):
                raise ValidationError(f"Entry {idx} must be an object.", field="files", code="invalid_zip_entry")
            fname = _unique_name(item.get("filename") or f"file_{idx + 1}.bin", used)
            if "data_uri" in item and isinstance(item["data_uri"], str):
                m = _SAFE_URI_RE.match(item["data_uri"])
                if not m:
                    raise ValidationError(f"Unsupported data URI for '{fname}'.", field="files", code="invalid_data_uri")
                try:
                    raw = base64.b64decode(m.group(2), validate=True)
                except Exception:
                    raise ValidationError(f"Malformed base64 data for '{fname}'.", field="files", code="invalid_data_uri") from None
            elif "text" in item and isinstance(item["text"], str):
                raw = item["text"].encode("utf-8")
            else:
                raise ValidationError(f"Entry '{fname}' requires 'data_uri' or 'text'.", field="files", code="invalid_zip_entry")

            total += len(raw)
            if total > MAX_ZIP_TOTAL_BYTES:
                raise PayloadTooLargeError(
                    f"Archive content exceeds the {MAX_ZIP_TOTAL_BYTES // (1024 * 1024)} MB safety limit.",
                    field="files",
                    code="zip_too_large",
                )
            zf.writestr(fname, raw)

    out_zip = (safe_filename(archive_name)[:80] or "DimenLab_Results") + ".zip"
    return buf.getvalue(), out_zip
