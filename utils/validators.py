"""Server-side input validation helpers.

Frontend validation is a convenience only: every API endpoint re-validates
here. Helpers raise :class:`ValidationError` with the offending field name so
the UI can highlight it.
"""
from __future__ import annotations

import io
import math
import re
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd

from config import Config
from utils.errors import PayloadTooLargeError, UnsupportedMediaError, ValidationError

SCALINGS = ("none", "standard", "minmax")
_SAFE_COLUMN_RE = re.compile(r"[\x00-\x1f\x7f]")


# ---------------------------------------------------------------- scalar params
def get_int(params: dict, name: str, default: int | None, minimum: int, maximum: int, *, required: bool = False) -> int:
    value = params.get(name, default)
    if value is None:
        if required:
            raise ValidationError(f"'{name}' is required.", field=name, code="missing_parameter")
        raise ValidationError(f"'{name}' is missing.", field=name, code="missing_parameter")
    if isinstance(value, bool):
        raise ValidationError(f"'{name}' must be an integer.", field=name, code="invalid_type")
    if isinstance(value, str) and re.fullmatch(r"-?\d+", value.strip()):
        value = int(value)
    if isinstance(value, float) and math.isfinite(value) and value == int(value):
        value = int(value)
    if not isinstance(value, (int, np.integer)):
        raise ValidationError(f"'{name}' must be an integer.", field=name, code="invalid_type")
    value = int(value)
    if not minimum <= value <= maximum:
        raise ValidationError(f"'{name}' must be between {minimum} and {maximum} (got {value}).", field=name, code="out_of_range")
    return value


def get_float(params: dict, name: str, default: float, minimum: float, maximum: float) -> float:
    value = params.get(name, default)
    if isinstance(value, bool):
        raise ValidationError(f"'{name}' must be a number.", field=name, code="invalid_type")
    if isinstance(value, str):
        try:
            value = float(value)
        except ValueError:
            raise ValidationError(f"'{name}' must be a number.", field=name, code="invalid_type") from None
    if not isinstance(value, (int, float, np.integer, np.floating)) or not math.isfinite(float(value)):
        raise ValidationError(f"'{name}' must be a finite number.", field=name, code="invalid_type")
    value = float(value)
    if not minimum <= value <= maximum:
        raise ValidationError(f"'{name}' must be between {minimum} and {maximum} (got {value}).", field=name, code="out_of_range")
    return value


def get_choice(params: dict, name: str, default: str, choices: Sequence[str]) -> str:
    value = params.get(name, default)
    if not isinstance(value, str) or value not in choices:
        raise ValidationError(f"'{name}' must be one of: {', '.join(choices)}.", field=name, code="invalid_choice")
    return value


def get_bool(params: dict, name: str, default: bool) -> bool:
    value = params.get(name, default)
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.lower() in {"true", "false", "1", "0"}:
        return value.lower() in {"true", "1"}
    raise ValidationError(f"'{name}' must be true or false.", field=name, code="invalid_type")


def get_int_list(params: dict, name: str, minimum: int, maximum: int, max_len: int = 64) -> list[int] | None:
    """Optional list of ints (e.g. class filter). ``None``/missing -> ``None``."""
    value = params.get(name)
    if value is None or value == "":
        return None
    if isinstance(value, str):
        value = [v for v in value.split(",") if v.strip() != ""]
    if not isinstance(value, (list, tuple)) or len(value) > max_len:
        raise ValidationError(f"'{name}' must be a list of integers.", field=name, code="invalid_type")
    out: list[int] = []
    for item in value:
        out.append(get_int({name: item}, name, None, minimum, maximum))
    return sorted(set(out))


def get_dataset_id(params: dict, allowed: Iterable[str], allow_custom: bool = False) -> str:
    value = params.get("dataset")
    allowed = list(allowed)
    valid = allowed + (["custom"] if allow_custom else [])
    if not isinstance(value, str) or value not in valid:
        raise ValidationError(f"'dataset' must be one of: {', '.join(valid)}.", field="dataset", code="unknown_dataset")
    return value


# ------------------------------------------------------------------ CSV uploads
_BINARY_MAGIC = (b"MZ", b"\x7fELF", b"PK\x03\x04", b"\x80\x04", b"\x80\x05", b"\x80\x03", b"%PDF", b"\xca\xfe\xba\xbe")


def sanitize_column_name(name: Any, position: int) -> str:
    """Make a column header safe to display and to re-export."""
    text = _SAFE_COLUMN_RE.sub("", str(name)).strip()
    if not text or text.lower().startswith("unnamed:"):
        text = f"column_{position + 1}"
    return text[:100]


def validate_csv_upload(filename: str | None, raw: bytes, cfg: Config) -> pd.DataFrame:
    """Validate an uploaded CSV and return it as a DataFrame.

    Nothing is executed, evaluated or stored: bytes are decoded as text and
    parsed with pandas' C parser. Pickles, executables, archives and other
    binary content are rejected before parsing.
    """
    name = (filename or "").strip()
    if not name.lower().endswith(".csv"):
        raise UnsupportedMediaError("Only .csv files are accepted.", code="unsupported_file_type", field="file")
    if len(raw) == 0:
        raise ValidationError("The uploaded file is empty.", code="empty_file", field="file")
    if len(raw) > cfg.max_upload_bytes:
        raise PayloadTooLargeError(
            f"File is {len(raw) / 1e6:.2f} MB; the limit is {cfg.max_upload_bytes / 1e6:.2f} MB.", code="file_too_large", field="file")
    head = raw[:8]
    if any(head.startswith(magic) for magic in _BINARY_MAGIC) or b"\x00" in raw[:8192]:
        raise UnsupportedMediaError("File looks binary (executable, archive, pickle or similar). Only plain-text CSV is accepted.",
                                    code="binary_file_rejected", field="file")
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise ValidationError("File is not valid UTF-8 text. Re-save the CSV with UTF-8 encoding.", code="invalid_encoding", field="file") from None
    if not text.strip():
        raise ValidationError("The uploaded file contains no data.", code="empty_file", field="file")
    try:
        df = pd.read_csv(io.StringIO(text), nrows=cfg.max_upload_rows + 1, on_bad_lines="error", skipinitialspace=True)
    except pd.errors.EmptyDataError:
        raise ValidationError("The CSV has no columns or data.", code="empty_file", field="file") from None
    except (pd.errors.ParserError, ValueError) as exc:
        first_line = str(exc).splitlines()[0][:200]
        raise ValidationError(f"Malformed CSV: {first_line}", code="malformed_csv", field="file") from None
    if df.shape[1] == 0 or df.shape[0] == 0:
        raise ValidationError("The CSV has a header but no data rows.", code="empty_dataset", field="file")
    if df.shape[0] > cfg.max_upload_rows:
        raise PayloadTooLargeError(
            f"CSV has more than {cfg.max_upload_rows:,} data rows. Sample the data first or raise DIMENLAB_MAX_UPLOAD_ROWS when self-hosting.",
            code="too_many_rows", field="file")
    if df.shape[1] > cfg.max_upload_columns:
        raise PayloadTooLargeError(f"CSV has {df.shape[1]:,} columns; the limit is {cfg.max_upload_columns:,}.", code="too_many_columns", field="file")
    df.columns = _dedupe([sanitize_column_name(c, i) for i, c in enumerate(df.columns)])
    return df


def _dedupe(names: list[str]) -> list[str]:
    seen: dict[str, int] = {}
    out = []
    for n in names:
        if n in seen:
            seen[n] += 1
            n = f"{n}_{seen[n]}"[:100]
        else:
            seen[n] = 0
        out.append(n)
    return out
