"""Metadata-free PNG encoding for grayscale / RGB arrays.

Encoding uses only ``zlib`` and ``struct`` so generated PNGs contain strictly
``IHDR``, ``IDAT`` and ``IEND`` chunks with no EXIF, text or colour metadata.
(Pillow is used only in ``services/image_compression.py`` to securely decode
and resize uploaded user images.)
Images are returned as ``data:image/png;base64,...`` URIs so the browser can
show and download them without extra requests.
"""
from __future__ import annotations

import base64
import struct
import zlib

import numpy as np

# 5-stop colour ramp (dark navy -> violet -> teal -> cyan -> near-white) for error maps.
_RAMP = np.array([[8, 12, 30], [76, 52, 160], [20, 150, 150], [80, 220, 230], [245, 252, 255]], dtype=np.float64)


def _chunk(tag: bytes, data: bytes) -> bytes:
    body = tag + data
    return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)


def encode_png(image: np.ndarray, scale: int = 1, compress_level: int = 6) -> bytes:
    """Encode a uint8 ``(H, W)`` grayscale or ``(H, W, 3)`` RGB array as metadata-free PNG bytes.

    ``scale`` upsamples with nearest-neighbour so small images stay crisp.
    """
    arr = np.asarray(image)
    if arr.dtype != np.uint8:
        raise ValueError("encode_png expects a uint8 array")
    if arr.ndim == 2:
        color_type, channels = 0, 1
    elif arr.ndim == 3 and arr.shape[2] == 3:
        color_type, channels = 2, 3
    else:
        raise ValueError("image must have shape (H, W) or (H, W, 3)")
    if scale > 1:
        arr = np.repeat(np.repeat(arr, scale, axis=0), scale, axis=1)
    h, w = arr.shape[:2]
    raw = arr.reshape(h, w * channels)
    filtered = np.concatenate([np.zeros((h, 1), dtype=np.uint8), raw], axis=1)  # filter type 0 per row
    ihdr = struct.pack(">IIBBBBB", w, h, 8, color_type, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", zlib.compress(filtered.tobytes(), compress_level)) + _chunk(b"IEND", b"")


def png_data_uri(image: np.ndarray, scale: int = 1, compress_level: int = 6) -> str:
    return "data:image/png;base64," + base64.b64encode(encode_png(image, scale, compress_level)).decode("ascii")


def to_uint8_display(values: np.ndarray, white_level: float = 1.0) -> np.ndarray:
    """Map values to 0-255 for DISPLAY ONLY (clipping happens here, never in metrics)."""
    return np.clip(np.asarray(values, dtype=np.float64) / white_level * 255.0, 0, 255).round().astype(np.uint8)


def normalize_to_uint8(values: np.ndarray) -> np.ndarray:
    """Min-max stretch to 0-255 (used for eigen-images, which have arbitrary scale/sign)."""
    v = np.asarray(values, dtype=np.float64)
    lo, hi = float(v.min()), float(v.max())
    if hi - lo < 1e-12:
        return np.zeros(v.shape, dtype=np.uint8)
    return ((v - lo) / (hi - lo) * 255.0).round().astype(np.uint8)


def colormap_error(values01: np.ndarray) -> np.ndarray:
    """Apply the error colour ramp to values in [0, 1] -> uint8 RGB."""
    v = np.clip(np.asarray(values01, dtype=np.float64), 0.0, 1.0) * (len(_RAMP) - 1)
    lo = np.floor(v).astype(int)
    hi = np.minimum(lo + 1, len(_RAMP) - 1)
    frac = (v - lo)[..., None]
    return (_RAMP[lo] * (1 - frac) + _RAMP[hi] * frac).round().astype(np.uint8)
