"""Image Compression Studio service: secure decoding, general-purpose SVD and Fashion-MNIST PCA.

Two distinct dimensionality-reduction methods are implemented here:

* **``svd`` — General-purpose truncated Singular Value Decomposition**
  Computes the exact thin SVD ``A = U @ diag(S) @ Vt`` per channel (grayscale
  or independent R, G, B channels) using NumPy and reconstructs the rank-``k``
  approximation ``A_hat = U[:, :k] @ diag(S[:k]) @ Vt[:k, :]``. Works on any
  photograph without a training set and preserves the processed width × height.

* **``fashion_pca`` — Fashion-MNIST PCA Reconstruction**
  Reuses the existing precomputed Fashion-MNIST PCA model
  (``services.reconstruction.load_fashion_model``). Converts an uploaded image
  to 28 × 28 grayscale, normalises pixel values to ``[0, 1]``, projects the 784
  features onto the first ``k`` principal components and reconstructs them.
  Never classifies uploaded images and warns clearly that this model is only
  suited to Fashion-MNIST-style clothing items.

Security & privacy:
* Uploaded bytes are validated by extension, magic bytes and Pillow format,
  checked against pixel-count and dimension limits before full decode
  (decompression-bomb defence), and processed purely in memory.
* Output PNGs are encoded via ``utils.image_utils.encode_png`` (``IHDR``,
  ``IDAT``, ``IEND`` chunks only), stripping all EXIF / ICC / text metadata.
* User images are never written to disk, cached or logged.
"""
from __future__ import annotations

import base64
import io
import json
import math
import time
import warnings as py_warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from scipy.ndimage import gaussian_filter

from config import Config
from services import metrics as base_metrics
from services.interpretation import interpret_image_compression
from services.reconstruction import load_fashion_model
from utils.errors import NotFoundError, PayloadTooLargeError, UnsupportedMediaError, ValidationError
from utils.image_utils import colormap_error, encode_png, png_data_uri, to_uint8_display
from utils.validators import get_bool, get_choice, get_float, get_int

METHODS = ("svd", "fashion_pca")
RANK_MODES = ("manual", "max_compression", "balanced", "max_quality")
ENERGY_TARGETS = (80.0, 85.0, 90.0, 95.0, 97.0, 99.0, 99.5)
MODE_DEFAULT_ENERGY = {"max_compression": 85.0, "balanced": 95.0, "max_quality": 99.0}

# Safe raster image extensions -> expected Pillow format family (for mismatch warnings only;
# valid raster images saved with a wrong extension such as WebP named .jpg are still decoded).
ALLOWED_EXTENSIONS: dict[str, str] = {
    ".jpg": "JPEG", ".jpeg": "JPEG", ".jpe": "JPEG", ".jfif": "JPEG",
    ".pjpeg": "JPEG", ".pjp": "JPEG", ".mpo": "MPO",
    ".png": "PNG", ".apng": "PNG",
    ".webp": "WEBP",
    ".avif": "AVIF", ".avifs": "AVIF",
    ".gif": "GIF",
    ".bmp": "BMP", ".dib": "DIB",
    ".tif": "TIFF", ".tiff": "TIFF",
    ".ico": "ICO", ".cur": "CUR",
    ".ppm": "PPM", ".pgm": "PPM", ".pbm": "PPM", ".pnm": "PPM", ".pfm": "PPM",
    ".tga": "TGA", ".icb": "TGA", ".vda": "TGA", ".vst": "TGA",
    ".pcx": "PCX", ".dcx": "DCX",
    ".qoi": "QOI",
    ".jp2": "JPEG2000", ".j2k": "JPEG2000", ".j2c": "JPEG2000", ".jpc": "JPEG2000",
    ".jpf": "JPEG2000", ".jpx": "JPEG2000",
    ".dds": "DDS",
    ".sgi": "SGI", ".bw": "SGI", ".rgb": "SGI", ".rgba": "SGI",
    ".ras": "SUN",
    ".xbm": "XBM", ".xpm": "XPM",
    ".icns": "ICNS",
    ".psd": "PSD",
}
HEIF_EXTENSIONS = {".heic", ".heif", ".hif"}
SVG_EXTENSIONS = {".svg", ".svgz"}

# Strict allowlist of safe raster Pillow formats (never EPS, PS, PDF, WMF, EMF, MPEG, HDF5, GRIB, etc.).
ALLOWED_FORMATS = {
    "JPEG", "MPO", "PNG", "APNG", "WEBP", "AVIF", "GIF", "BMP", "DIB", "TIFF",
    "ICO", "CUR", "PPM", "TGA", "PCX", "DCX", "QOI", "JPEG2000", "DDS", "SGI",
    "SUN", "XBM", "XPM", "ICNS", "PSD", "HEIF", "HEIC",
}
_FORMAT_ALIASES = {
    "MPO": {"JPEG", "MPO"},
    "JPEG": {"JPEG", "MPO"},
    "BMP": {"BMP", "DIB"},
    "DIB": {"BMP", "DIB"},
    "PNG": {"PNG", "APNG"},
    "APNG": {"PNG", "APNG"},
    "ICO": {"ICO", "CUR"},
    "CUR": {"ICO", "CUR"},
    "HEIF": {"HEIF", "HEIC"},
    "HEIC": {"HEIF", "HEIC"},
}
_HEIF_READY: bool | None = None

Image.init()
_SAFE_OPEN_FORMATS = tuple(sorted(f for f in ALLOWED_FORMATS if f in Image.OPEN))

_BAD_MAGIC = (
    b"MZ", b"\x7fELF", b"PK\x03\x04", b"PK\x05\x06",
    b"\x80\x03", b"\x80\x04", b"\x80\x05", b"%PDF", b"%!",
    b"\xca\xfe\xba\xbe",
)
# Float64 SVD roundoff at full rank differs slightly across BLAS builds (e.g. Windows vs Linux AVX-512);
# 1e-26 corresponds to 260 dB PSNR, far beyond 8-bit (~48 dB) or 16-bit (~96 dB) precision.
_PSNR_ZERO_THRESHOLD = 1e-26
_FASHION_DISPLAY_SCALE = 8   # 28 -> 224 px nearest-neighbour preview


@dataclass(frozen=True)
class CompressionParams:
    method: str
    rank: int
    aspect_pad: bool = False
    invert: bool = False
    mode: str = "manual"
    target_energy: float | None = None


@dataclass(frozen=True)
class DecodedImage:
    array01: np.ndarray        # float64 in [0, 1], shape (H, W) or (H, W, 3)
    is_grayscale: bool
    orig_width: int
    orig_height: int
    proc_width: int
    proc_height: int
    orig_format: str
    orig_mode: str
    upload_bytes: int
    was_resized: bool
    notes: list[str]
    warnings: list[str]


# ------------------------------------------------------------------ samples
def _samples_root(cfg: Config) -> Path:
    return Path(__file__).resolve().parents[1] / "static" / "assets" / "samples"


def list_samples(cfg: Config) -> list[dict[str, Any]]:
    meta_path = cfg.metadata_dir / "sample_images.json"
    if not meta_path.exists():
        return []
    raw = json.loads(meta_path.read_text(encoding="utf-8"))
    out: list[dict[str, Any]] = []
    root = _samples_root(cfg)
    for item in raw.get("samples", []):
        path = root / item["filename"]
        if not path.is_file():
            continue
        out.append({
            "id": item["id"],
            "label": item["label"],
            "category": item["category"],
            "description": item["description"],
            "suggested_method": item.get("suggested_method", "svd"),
            "width": int(item["width"]),
            "height": int(item["height"]),
            "mode": item["mode"],
            "file_bytes": int(path.stat().st_size),
            "url": f"/static/assets/samples/{item['filename']}",
            "source": item.get("source", ""),
        })
    return out


def load_sample_bytes(cfg: Config, sample_id: str) -> tuple[str, bytes, dict[str, Any]]:
    if not isinstance(sample_id, str) or not sample_id.strip():
        raise ValidationError("Invalid sample_id.", field="sample_id", code="invalid_sample")
    meta_path = cfg.metadata_dir / "sample_images.json"
    if not meta_path.exists():
        raise NotFoundError("Sample image metadata is missing.", code="sample_unavailable")
    raw_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    root = _samples_root(cfg).resolve()
    for item in raw_meta.get("samples", []):
        if item.get("id") == sample_id:
            fname = Path(str(item.get("filename", ""))).name
            target = (root / fname).resolve()
            if target.parent != root or not target.is_file():
                raise NotFoundError("Sample image file is missing.", code="sample_unavailable")
            return fname, target.read_bytes(), item
    raise NotFoundError(f"Unknown sample image '{sample_id[:40]}'.", code="unknown_sample")


# ------------------------------------------------------------------ validation
def parse_compression_params(raw: dict[str, Any], cfg: Config) -> CompressionParams:
    method = get_choice(raw, "method", "svd", METHODS)
    mode = get_choice(raw, "mode", "manual", RANK_MODES)
    target_energy: float | None = None
    raw_te = raw.get("target_energy")
    if raw_te is not None and str(raw_te).strip() != "":
        val = get_float({"target_energy": raw_te}, "target_energy", 95.0, 1.0, 100.0)
        if not any(abs(val - t) < 1e-6 for t in ENERGY_TARGETS):
            raise ValidationError(
                f"'target_energy' must be one of: {', '.join(str(int(t) if t.is_integer() else t) for t in ENERGY_TARGETS)}.",
                field="target_energy",
                code="invalid_choice",
            )
        target_energy = val
    elif mode in MODE_DEFAULT_ENERGY:
        target_energy = MODE_DEFAULT_ENERGY[mode]

    if method == "fashion_pca":
        max_rank = min(200, cfg.max_svd_rank)
        default_rank = min(50, max_rank)
    else:
        max_rank = cfg.max_svd_rank
        default_rank = min(50, max_rank)
    rank = get_int(raw, "rank", default_rank, 1, max_rank)
    aspect_pad = get_bool(raw, "aspect_pad", False)
    invert = get_bool(raw, "invert", False)
    return CompressionParams(method=method, rank=rank, aspect_pad=aspect_pad, invert=invert, mode=mode, target_energy=target_energy)


def _ensure_heif_plugin() -> bool:
    """Lazily register optional ``pillow-heif`` for HEIC/HEIF photos if installed."""
    global _HEIF_READY, _SAFE_OPEN_FORMATS
    if _HEIF_READY is not None:
        return _HEIF_READY
    try:
        import importlib
        mod = importlib.import_module("pillow_heif")
        mod.register_heif_opener()
        Image.init()
        _SAFE_OPEN_FORMATS = tuple(sorted(f for f in ALLOWED_FORMATS if f in Image.OPEN))
        _HEIF_READY = True
    except Exception:
        _HEIF_READY = False
    return _HEIF_READY


def _is_heif_magic(raw: bytes) -> bool:
    if len(raw) < 12 or raw[4:8] != b"ftyp":
        return False
    brand = raw[8:12].lower()
    return brand in {b"heic", b"heix", b"hevc", b"hevx", b"heim", b"heis", b"hevm", b"hevs", b"mif1", b"msf1"}


def _check_magic(raw: bytes) -> None:
    head = raw[:16]
    stripped = head.lstrip()
    if any(head.startswith(m) for m in _BAD_MAGIC) or stripped.lower().startswith((b"<svg", b"<?xml", b"<!doctype html", b"<html", b"<script")):
        raise UnsupportedMediaError(
            "File content is not a supported raster image (executables, archives, PDFs, SVG/XML and scripts are rejected).",
            code="unsupported_image_content",
            field="file",
        )


def _flatten_alpha(img: Image.Image, is_gray: bool) -> Image.Image:
    if is_gray:
        rgba = img.convert("LA")
        bg = Image.new("LA", rgba.size, (255, 255))
        return Image.alpha_composite(bg, rgba).convert("L")
    rgba = img.convert("RGBA")
    bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
    return Image.alpha_composite(bg, rgba).convert("RGB")


def _formats_match(expected: str | None, actual: str) -> bool:
    if not expected:
        return True
    if expected == actual:
        return True
    return actual in _FORMAT_ALIASES.get(expected, set())


def _normalize_to_image(im: Image.Image, orig_mode: str) -> tuple[Image.Image, bool, list[str]]:
    """Convert any decoded Pillow mode cleanly to 8-bit ``L`` or ``RGB``."""
    warns: list[str] = []
    is_gray = orig_mode in {"1", "L", "LA", "La", "I", "F"} or orig_mode.startswith("I;16")
    has_alpha = (
        orig_mode in {"RGBA", "RGBa", "LA", "La", "PA"}
        or (orig_mode == "P" and "transparency" in im.info)
    )
    if has_alpha:
        im = _flatten_alpha(im, is_gray)
        warns.append("Transparency (alpha channel) was flattened onto a white background before compression.")
    elif orig_mode.startswith("I;16"):
        arr16 = np.asarray(im, dtype=np.float64)
        if orig_mode == "I;16S":
            arr16 = arr16 + 32768.0
        im = Image.fromarray(np.clip(arr16 / 257.0, 0, 255).round().astype(np.uint8), mode="L")
    elif orig_mode in {"I", "F"}:
        arrf = np.asarray(im, dtype=np.float64)
        if not np.isfinite(arrf).all():
            arrf = np.nan_to_num(arrf, nan=0.0, posinf=255.0, neginf=0.0)
        lo, hi = float(arrf.min()), float(arrf.max())
        if hi <= 1.0 and lo >= 0.0:
            scaled = arrf * 255.0
        elif hi <= 255.0 and lo >= 0.0:
            scaled = arrf
        elif hi > lo:
            scaled = (arrf - lo) / (hi - lo) * 255.0
        else:
            scaled = np.zeros_like(arrf)
        im = Image.fromarray(np.clip(scaled, 0, 255).round().astype(np.uint8), mode="L")
    elif is_gray:
        im = im.convert("L")
    else:
        im = im.convert("RGB")
    return im, is_gray, warns


def decode_and_validate_image(filename: str | None, raw: bytes, cfg: Config, *, resize_to_max: bool = True) -> DecodedImage:
    """Strictly validate, safely decode (no decompression bombs), strip metadata and optionally resize."""
    name = (filename or "").strip()
    ext = Path(name).suffix.lower()
    if ext in SVG_EXTENSIONS:
        raise UnsupportedMediaError(
            "SVG is a vector XML format and cannot be processed as a pixel matrix. Export it as PNG, WebP or JPG first.",
            code="unsupported_file_type",
            field="file",
        )
    if ext and ext not in ALLOWED_EXTENSIONS and ext not in HEIF_EXTENSIONS:
        raise UnsupportedMediaError(
            "Unsupported file extension. Upload a raster image such as JPG, JPEG, PNG, WebP, AVIF, GIF, BMP, TIFF, ICO, PPM, TGA, PCX, QOI or JPEG 2000.",
            code="unsupported_file_type",
            field="file",
        )
    if len(raw) == 0:
        raise ValidationError("The uploaded image file is empty.", code="empty_file", field="file")
    if len(raw) > cfg.max_image_upload_bytes:
        raise PayloadTooLargeError(
            f"Image is {len(raw) / 1048576:.2f} MB; the limit is {cfg.max_image_upload_bytes / 1048576:.2f} MB.",
            code="file_too_large",
            field="file",
        )
    _check_magic(raw)

    is_heif = ext in HEIF_EXTENSIONS or _is_heif_magic(raw)
    if is_heif and not _ensure_heif_plugin():
        raise UnsupportedMediaError(
            "HEIC/HEIF photos require the optional 'pillow-heif' package (pip install pillow-heif) on this server, or convert the image to JPG, PNG or WebP first.",
            code="heif_not_supported",
            field="file",
        )

    expected_format = ALLOWED_EXTENSIONS.get(ext) if ext else None
    if ext in HEIF_EXTENSIONS:
        expected_format = "HEIF"
    warns: list[str] = []
    notes: list[str] = []

    def _open_checked() -> Image.Image:
        with py_warnings.catch_warnings():
            py_warnings.simplefilter("error", Image.DecompressionBombWarning)
            try:
                im = Image.open(io.BytesIO(raw), formats=_SAFE_OPEN_FORMATS)
            except (Image.DecompressionBombError, Image.DecompressionBombWarning):
                raise PayloadTooLargeError(
                    f"Image exceeds the decompression-bomb safety limit ({cfg.max_image_pixels:,} pixels).",
                    code="image_too_many_pixels",
                    field="file",
                ) from None
            except (UnidentifiedImageError, OSError, SyntaxError, ValueError):
                raise ValidationError(
                    "The uploaded file is corrupt or not a supported raster image.",
                    code="corrupt_image",
                    field="file",
                ) from None
        return im

    # Pass 1: header & integrity verification BEFORE pixel decode.
    im_check = _open_checked()
    try:
        actual_format = (im_check.format or "").upper()
        if actual_format not in ALLOWED_FORMATS:
            raise UnsupportedMediaError(
                f"Image format '{actual_format or 'unknown'}' is not in the safe raster allowlist.",
                code="unsupported_image_content",
                field="file",
            )
        if expected_format and not _formats_match(expected_format, actual_format):
            warns.append(
                f"File extension '{ext}' did not match its actual image format ({actual_format}); decoded safely as {actual_format}."
            )
        w0, h0 = im_check.size
        if w0 <= 0 or h0 <= 0:
            raise ValidationError("Image has invalid dimensions.", code="corrupt_image", field="file")
        if max(w0, h0) > cfg.max_image_raw_dim:
            raise PayloadTooLargeError(
                f"Image dimensions ({w0} × {h0} px) exceed the maximum allowed raw side ({cfg.max_image_raw_dim:,} px).",
                code="image_dimensions_too_large",
                field="file",
            )
        if w0 * h0 > cfg.max_image_pixels:
            raise PayloadTooLargeError(
                f"Image contains {w0 * h0:,} pixels; the safety limit is {cfg.max_image_pixels:,} pixels.",
                code="image_too_many_pixels",
                field="file",
            )
        with py_warnings.catch_warnings():
            py_warnings.simplefilter("error", Image.DecompressionBombWarning)
            im_check.verify()
    except (UnsupportedMediaError, PayloadTooLargeError, ValidationError):
        raise
    except (Image.DecompressionBombError, Image.DecompressionBombWarning):
        raise PayloadTooLargeError(
            f"Image exceeds the decompression-bomb safety limit ({cfg.max_image_pixels:,} pixels).",
            code="image_too_many_pixels",
            field="file",
        ) from None
    except Exception:
        raise ValidationError(
            "The uploaded image appears truncated or corrupt.",
            code="corrupt_image",
            field="file",
        ) from None
    finally:
        im_check.close()

    # Pass 2: safe pixel decode (verify() closes the decoder, so reopen from memory).
    im = _open_checked()
    try:
        actual_format = (im.format or "").upper()
        n_frames = int(getattr(im, "n_frames", 1))
        if n_frames > 1:
            im.seek(0)
            if actual_format == "MPO":
                warns.append(f"Multi-picture camera image (MPO, {n_frames} frames) detected; primary frame was used and secondary frames/metadata were stripped.")
            else:
                warns.append(f"Multi-frame/animated image detected ({n_frames} frames); only the first frame was used and extra frames/metadata were stripped.")

        orig_mode = im.mode
        # Copy frame 0 before exif_transpose so multi-frame/palette decoders remain intact.
        im.load()
        try:
            exif_fixed = ImageOps.exif_transpose(im)
            if exif_fixed is not im:
                im.close()
                im = exif_fixed
        except Exception:
            # Malformed EXIF metadata must not crash processing or persist into output.
            warns.append("Malformed EXIF orientation metadata was ignored and stripped.")

        w_orig, h_orig = im.size
        if w_orig * h_orig > cfg.max_image_pixels or max(w_orig, h_orig) > cfg.max_image_raw_dim:
            raise PayloadTooLargeError(
                f"Image dimensions ({w_orig} × {h_orig} px) exceed safety limits.",
                code="image_too_many_pixels",
                field="file",
            )

        im, is_gray, mode_warns = _normalize_to_image(im, orig_mode)
        warns.extend(mode_warns)

        was_resized = False
        if resize_to_max and max(im.size) > cfg.max_image_dimension:
            im.thumbnail((cfg.max_image_dimension, cfg.max_image_dimension), Image.Resampling.LANCZOS)
            was_resized = True
            warns.append(
                f"Uploaded image ({w_orig} × {h_orig} px) exceeded the safe processing limit "
                f"({cfg.max_image_dimension} px on the longest side) on the '{cfg.profile}' profile "
                f"and was proportionally resized to {im.size[0]} × {im.size[1]} px before compression."
            )

        # Build a clean metadata-free array directly from decoded pixels.
        arr_u8 = np.asarray(im, dtype=np.uint8).copy()
        w_proc, h_proc = im.size
        notes.append("All source metadata (EXIF, ICC profile, comments, text chunks) was stripped during processing.")
        return DecodedImage(
            array01=arr_u8.astype(np.float64) / 255.0,
            is_grayscale=is_gray,
            orig_width=w_orig,
            orig_height=h_orig,
            proc_width=w_proc,
            proc_height=h_proc,
            orig_format=actual_format,
            orig_mode=orig_mode,
            upload_bytes=len(raw),
            was_resized=was_resized,
            notes=notes,
            warnings=warns,
        )
    except (UnsupportedMediaError, PayloadTooLargeError, ValidationError):
        raise
    except (Image.DecompressionBombError, Image.DecompressionBombWarning):
        raise PayloadTooLargeError(
            f"Image exceeds the decompression-bomb safety limit ({cfg.max_image_pixels:,} pixels).",
            code="image_too_many_pixels",
            field="file",
        ) from None
    except Exception:
        raise ValidationError(
            "Could not decode the uploaded image pixels.",
            code="corrupt_image",
            field="file",
        ) from None
    finally:
        im.close()


# ------------------------------------------------------------------ metrics
def _psnr_from_mse(mse: float, data_range: float = 1.0) -> tuple[float | None, bool, str]:
    """Compute PSNR in dB safely without ever emitting Infinity/NaN for JSON."""
    if not math.isfinite(mse) or mse < 0.0:
        return None, False, "N/A"
    if mse <= _PSNR_ZERO_THRESHOLD:
        return None, True, "∞ dB (exact match)"
    val = 10.0 * math.log10((data_range * data_range) / mse)
    return float(val), False, f"{val:.2f} dB"


def _ssim_2d(x: np.ndarray, y: np.ndarray, data_range: float = 1.0) -> float:
    """Wang et al. (2004) SSIM with a Gaussian window (sigma=1.5, truncate=3.3333 -> 11x11)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    h, w = x.shape
    min_dim = min(h, w)
    if np.allclose(x, y, rtol=0.0, atol=1e-15):
        return 1.0
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    if min_dim < 3:
        mu_x, mu_y = float(x.mean()), float(y.mean())
        vx, vy = float(x.var()), float(y.var())
        vxy = float(np.mean((x - mu_x) * (y - mu_y)))
        num = (2.0 * mu_x * mu_y + c1) * (2.0 * vxy + c2)
        den = (mu_x * mu_x + mu_y * mu_y + c1) * (vx + vy + c2)
        return float(max(-1.0, min(1.0, num / den)))

    if min_dim >= 11:
        sigma, truncate = 1.5, 5.0 / 1.5
    else:
        win = min_dim if min_dim % 2 == 1 else min_dim - 1
        sigma = max(0.5, win / 7.0)
        truncate = (win // 2) / sigma

    mu_x = gaussian_filter(x, sigma=sigma, truncate=truncate, mode="reflect")
    mu_y = gaussian_filter(y, sigma=sigma, truncate=truncate, mode="reflect")
    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y

    vx = np.maximum(0.0, gaussian_filter(x * x, sigma=sigma, truncate=truncate, mode="reflect") - mu_x2)
    vy = np.maximum(0.0, gaussian_filter(y * y, sigma=sigma, truncate=truncate, mode="reflect") - mu_y2)
    vxy = gaussian_filter(x * y, sigma=sigma, truncate=truncate, mode="reflect") - mu_xy

    num = (2.0 * mu_xy + c1) * (2.0 * vxy + c2)
    den = (mu_x2 + mu_y2 + c1) * (vx + vy + c2)
    ssim_map = num / den
    val = float(np.mean(ssim_map))
    return float(max(-1.0, min(1.0, val)))


def compute_ssim(orig: np.ndarray, recon: np.ndarray, data_range: float = 1.0) -> float:
    if orig.ndim == 2:
        return _ssim_2d(orig, recon, data_range=data_range)
    return float(np.mean([_ssim_2d(orig[:, :, c], recon[:, :, c], data_range=data_range) for c in range(orig.shape[2])]))


def _image_error_metrics(orig: np.ndarray, recon: np.ndarray) -> dict[str, Any]:
    """Compute MSE, RMSE, PSNR and SSIM in normalised [0, 1] pixel space (plus 0-255 equivalent MSE/RMSE)."""
    mse = base_metrics.reconstruction_mse(orig, recon)
    rmse = math.sqrt(mse)
    psnr_db, psnr_inf, psnr_label = _psnr_from_mse(mse, data_range=1.0)
    ssim = compute_ssim(orig, recon, data_range=1.0)
    return {
        "mse": mse,
        "rmse": rmse,
        "mse_255_scale": mse * (255.0 ** 2),
        "rmse_255_scale": rmse * 255.0,
        "psnr_db": psnr_db,
        "psnr_infinite": psnr_inf,
        "psnr_label": psnr_label,
        "ssim": ssim,
        "perfect_reconstruction": psnr_inf,
    }


def _downsample_indices(length: int, max_points: int = 256) -> list[int]:
    if length <= max_points:
        return list(range(length))
    idx = np.linspace(0, length - 1, max_points).round().astype(int).tolist()
    return sorted(set(idx))


def _data_uri_bytes(png_bytes: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")


def _error_heatmap_stats(orig: np.ndarray, recon: np.ndarray) -> tuple[np.ndarray, float, float, float]:
    abs_err = np.abs(orig - recon)
    per_pixel = abs_err if abs_err.ndim == 2 else np.mean(abs_err, axis=2)
    err_max = float(per_pixel.max())
    err_mean = float(per_pixel.mean())
    err_p95 = float(np.percentile(per_pixel, 95))
    denom = max(err_max, 1e-6)
    heat_rgb = colormap_error(per_pixel / denom)
    return heat_rgb, err_max, err_mean, err_p95


# ------------------------------------------------------------------ Method B: SVD
def decompose_svd(arr01: np.ndarray) -> dict[str, Any]:
    """Compute exact thin SVD ONCE per channel so single-rank, auto-rank and multi-rank reuse it."""
    h, w = arr01.shape[:2]
    is_gray = arr01.ndim == 2
    channels = [arr01] if is_gray else [arr01[:, :, c] for c in range(3)]
    names = ["Gray"] if is_gray else ["R", "G", "B"]
    max_r = min(h, w)
    # Use float64 up to 512 px for exact numerical fidelity; float32 above 512 px cuts peak RAM roughly in half.
    svd_dtype = np.float64 if max(h, w) <= 512 else np.float32

    u_list: list[np.ndarray] = []
    s_list: list[np.ndarray] = []
    vt_list: list[np.ndarray] = []
    channel_ranks: dict[str, int] = {}
    channel_sq_totals: list[float] = []
    total_sq_cum = np.zeros(max_r, dtype=np.float64)
    total_sq_sum = 0.0

    for ch_name, ch in zip(names, channels):
        u, s, vt = np.linalg.svd(np.asarray(ch, dtype=svd_dtype), full_matrices=False)
        eps = np.finfo(svd_dtype).eps
        tol = float(max(h, w) * eps * (float(s[0]) if s.size else 0.0))
        num_rank = int(np.sum(s > tol)) if s.size and float(s[0]) > 0.0 else 0
        channel_ranks[ch_name] = num_rank

        s64 = s.astype(np.float64)
        s_sq = s64 * s64
        ch_total = float(s_sq.sum())
        channel_sq_totals.append(ch_total)
        total_sq_sum += ch_total
        total_sq_cum += np.cumsum(s_sq)

        u_list.append(u)
        s_list.append(s)
        vt_list.append(vt)

    cum_energy_total = np.ones(max_r, dtype=np.float64) if total_sq_sum == 0.0 else (total_sq_cum / total_sq_sum)
    return {
        "names": names,
        "is_gray": is_gray,
        "height": h,
        "width": w,
        "max_rank": max_r,
        "u": u_list,
        "s": s_list,
        "vt": vt_list,
        "channel_ranks": channel_ranks,
        "channel_sq_totals": channel_sq_totals,
        "total_sq_sum": total_sq_sum,
        "cum_energy_total": cum_energy_total,
        "compute_dtype": str(svd_dtype.__name__),
    }


def recommend_rank_from_svd(decomp: dict[str, Any], target_energy_pct: float, mode: str) -> dict[str, Any]:
    """Find smallest rank k whose combined Frobenius squared-singular-value energy >= target."""
    target_ratio = float(target_energy_pct) / 100.0
    cum = decomp["cum_energy_total"]
    max_r = decomp["max_rank"]
    h, w = decomp["height"], decomp["width"]
    ch = len(decomp["names"])
    orig_scalars = h * w * ch

    if decomp["total_sq_sum"] == 0.0:
        rec_k = 1
        reason = "Zero-energy (solid black) image: any rank >= 1 reproduces it identically, so k=1 is minimal."
    else:
        hits = np.flatnonzero(cum >= target_ratio - 1e-12)
        rec_k = int(hits[0]) + 1 if len(hits) else max_r
        if decomp["is_gray"]:
            agg_desc = "single grayscale channel Frobenius norm²"
        else:
            agg_desc = "summed Frobenius norm² across R, G and B channels"
        reason = (
            f"Smallest rank reaching {target_energy_pct:g}% cumulative squared singular-value energy "
            f"({agg_desc}): k={rec_k} retains {cum[rec_k - 1] * 100:.2f}%."
        )
        if decomp["channel_ranks"] and max(decomp["channel_ranks"].values()) <= 1:
            reason = f"Constant / rank-1 image detected (matrix rank {max(decomp['channel_ranks'].values())}): k=1 captures 100% of energy."
            rec_k = 1

    lr_scalars = rec_k * (h + w + 1) * ch
    per_ch = {}
    for name, s_arr, ch_tot in zip(decomp["names"], decomp["s"], decomp["channel_sq_totals"]):
        s64 = s_arr[:rec_k].astype(np.float64)
        per_ch[name] = 1.0 if ch_tot == 0.0 else float(np.sum(s64 * s64) / ch_tot)

    return {
        "mode": mode,
        "target_energy_pct": float(target_energy_pct),
        "recommended_rank": rec_k,
        "retained_energy": float(cum[rec_k - 1]),
        "per_channel_energy": per_ch,
        "estimated_scalars": int(lr_scalars),
        "original_scalars": int(orig_scalars),
        "scalar_ratio": float(orig_scalars / lr_scalars),
        "reason": reason,
        "aggregation_note": (
            "For RGB images, energy is aggregated as sum_c(sum_{i<=k} σ_{c,i}²) / sum_c(sum_i σ_{c,i}²) "
            "(total tensor Frobenius norm² ratio across R, G and B). Per-channel energy is also reported."
            if not decomp["is_gray"]
            else "Grayscale energy ratio equals sum_{i<=k} σᵢ² / sum_i σᵢ² (Frobenius norm² ratio)."
        ),
        "caveat": "Retained singular-value energy is a mathematical variance/energy ratio — NOT classification accuracy or guaranteed perceptual image quality.",
    }


def _reconstruct_from_svd(decomp: dict[str, Any], k: int) -> np.ndarray:
    recons = [(u[:, :k] * s[:k]) @ vt[:k, :] for u, s, vt in zip(decomp["u"], decomp["s"], decomp["vt"])]
    arr = recons[0] if decomp["is_gray"] else np.stack(recons, axis=2)
    return arr.astype(np.float64, copy=False)


def _svd_info_at_k(decomp: dict[str, Any], k: int) -> dict[str, Any]:
    max_r = decomp["max_rank"]
    sample_idx = _downsample_indices(max_r, 200)
    if (k - 1) not in sample_idx and 0 <= k - 1 < max_r:
        sample_idx = sorted(set([*sample_idx, k - 1]))
    channel_energy: dict[str, float] = {}
    sv_curves: dict[str, list[float]] = {}
    cum_curves: dict[str, list[float]] = {}
    for ch_name, s_arr, ch_total in zip(decomp["names"], decomp["s"], decomp["channel_sq_totals"]):
        s64 = s_arr.astype(np.float64)
        s_sq = s64 * s64
        ch_kept = float(s_sq[:k].sum())
        channel_energy[ch_name] = 1.0 if ch_total == 0.0 else ch_kept / ch_total
        ch_cum = np.ones(max_r, dtype=np.float64) if ch_total == 0.0 else np.cumsum(s_sq) / ch_total
        sv_curves[ch_name] = [round(float(s64[i]), 5) for i in sample_idx]
        cum_curves[ch_name] = [round(float(ch_cum[i]), 6) for i in sample_idx]
    return {
        "channel_names": decomp["names"],
        "channel_ranks": decomp["channel_ranks"],
        "original_matrix_rank": int(max(decomp["channel_ranks"].values())) if decomp["channel_ranks"] else 0,
        "retained_energy": float(decomp["cum_energy_total"][k - 1]),
        "retained_energy_per_channel": channel_energy,
        "compute_dtype": decomp["compute_dtype"],
        "spectrum": {
            "ranks": [i + 1 for i in sample_idx],
            "singular_values": sv_curves,
            "cumulative_energy_per_channel": cum_curves,
            "cumulative_energy_total": [round(float(decomp["cum_energy_total"][i]), 6) for i in sample_idx],
            "selected_rank": k,
            "max_rank": max_r,
            "downsampled": len(sample_idx) < max_r,
        },
    }


def _run_svd_core(arr01: np.ndarray, k: int) -> tuple[np.ndarray, list[tuple[np.ndarray, np.ndarray, np.ndarray]], dict[str, Any]]:
    """Run exact thin SVD once per channel and return (unclipped_recon, factors, info)."""
    decomp = decompose_svd(arr01)
    recon = _reconstruct_from_svd(decomp, k)
    factors = [(u[:, :k].astype(np.float32), s[:k].astype(np.float32), vt[:k, :].astype(np.float32)) for u, s, vt in zip(decomp["u"], decomp["s"], decomp["vt"])]
    return recon, factors, _svd_info_at_k(decomp, k)


def _run_svd(decoded: DecodedImage, params: CompressionParams, cfg: Config, t_decode: float, t_start: float) -> tuple[dict[str, Any], list[str]]:
    h, w = decoded.proc_height, decoded.proc_width
    max_possible = min(h, w)
    if params.mode == "manual" and params.rank > max_possible:
        raise ValidationError(
            f"Requested rank k={params.rank} exceeds the maximum possible rank min({h}, {w}) = {max_possible} for this image.",
            field="rank",
            code="invalid_rank",
        )
    channels = 1 if decoded.is_grayscale else 3
    warns = list(decoded.warnings)
    notes = list(decoded.notes)

    t_comp0 = time.perf_counter()
    decomp = decompose_svd(decoded.array01)
    rec_target = params.target_energy if params.target_energy is not None else 95.0
    recommendation = recommend_rank_from_svd(decomp, rec_target, params.mode)
    k = recommendation["recommended_rank"] if params.mode != "manual" else params.rank
    recommendation["selected_rank"] = k
    recon = _reconstruct_from_svd(decomp, k)
    svd_info = _svd_info_at_k(decomp, k)
    t_comp = time.perf_counter() - t_comp0

    unclipped_metrics = _image_error_metrics(decoded.array01, recon)
    clipped_arr = np.clip(recon, 0.0, 1.0)
    clipped_metrics = _image_error_metrics(decoded.array01, clipped_arr)
    pixels_clipped = int(np.sum((recon < 0.0) | (recon > 1.0)))

    # Storage math: honest comparison of scalar counts, float32/float16 factors, and encoded PNGs.
    orig_scalars = h * w * channels
    low_rank_scalars = k * (h + w + 1) * channels
    break_even_rank = int((h * w) // (h + w + 1))
    scalar_ratio = orig_scalars / low_rank_scalars
    scalar_change_pct = (1.0 - low_rank_scalars / orig_scalars) * 100.0

    orig_uint8_bytes = h * w * channels
    orig_float32_bytes = orig_scalars * 4
    low_rank_float32_bytes = low_rank_scalars * 4
    low_rank_float16_bytes = low_rank_scalars * 2

    reduces_scalar = low_rank_scalars < orig_scalars
    reduces_f32_vs_u8 = low_rank_float32_bytes < orig_uint8_bytes

    t_enc0 = time.perf_counter()
    orig_u8 = to_uint8_display(decoded.array01, 1.0)
    recon_u8 = to_uint8_display(recon, 1.0)
    heat_rgb, err_max, err_mean, err_p95 = _error_heatmap_stats(decoded.array01, recon)

    orig_png = encode_png(orig_u8, scale=1, compress_level=6)
    recon_png = encode_png(recon_u8, scale=1, compress_level=6)
    heat_png = encode_png(heat_rgb, scale=1, compress_level=6)
    t_enc = time.perf_counter() - t_enc0

    reduces_vs_upload = len(recon_png) < decoded.upload_bytes
    reduces_vs_proc_png = len(recon_png) < len(orig_png)

    if not reduces_scalar:
        warns.append(
            f"Rank k={k} requires {low_rank_scalars:,} low-rank scalars, which is MORE than the "
            f"{orig_scalars:,} original pixel scalars (break-even rank is k={break_even_rank}). No mathematical storage reduction occurs."
        )
    elif not reduces_f32_vs_u8:
        notes.append(
            f"Mathematical scalar count drops ({low_rank_scalars:,} vs {orig_scalars:,}), "
            f"but storing factors in float32 ({low_rank_float32_bytes:,} bytes) is larger than raw 8-bit pixels ({orig_uint8_bytes:,} bytes)."
        )
    if not reduces_vs_upload:
        notes.append(
            f"Actual reconstructed PNG ({len(recon_png):,} bytes) is larger than the uploaded {decoded.orig_format} file "
            f"({decoded.upload_bytes:,} bytes) because {decoded.orig_format} uses entropy/transform coding and lossless PNG does not."
        )

    notes.append(
        "MSE, RMSE, PSNR and SSIM are computed on the unclipped floating-point reconstruction in [0, 1] space. "
        "Display-clipped [0, 1] metrics are listed separately for transparency."
    )
    if not decoded.is_grayscale:
        notes.append("RGB channels (R, G, B) were decomposed independently with truncated SVD; error heatmap shows mean absolute error across the 3 channels.")
    if k == max_possible:
        notes.append("Selected rank equals the maximum possible matrix rank min(H, W); reconstruction matches the processed image up to floating-point precision.")

    storage = {
        "original_upload_bytes": decoded.upload_bytes,
        "processed_png_bytes": len(orig_png),
        "reconstructed_png_bytes": len(recon_png),
        "original_scalars": orig_scalars,
        "low_rank_scalars": low_rank_scalars,
        "formula": f"{k} × ({h} + {w} + 1) × {channels} = {low_rank_scalars:,} vs {h} × {w} × {channels} = {orig_scalars:,} scalars",
        "original_uint8_bytes": orig_uint8_bytes,
        "original_float32_bytes": orig_float32_bytes,
        "low_rank_float32_bytes": low_rank_float32_bytes,
        "low_rank_float16_bytes": low_rank_float16_bytes,
        "estimated_scalar_ratio": scalar_ratio,
        "estimated_scalar_change_pct": scalar_change_pct,
        "estimated_float32_vs_uint8_ratio": orig_uint8_bytes / low_rank_float32_bytes,
        "actual_png_vs_upload_ratio": decoded.upload_bytes / len(recon_png) if len(recon_png) else None,
        "actual_png_vs_processed_png_ratio": len(orig_png) / len(recon_png) if len(recon_png) else None,
        "reduces_scalar_count": reduces_scalar,
        "reduces_vs_uint8_as_float32": reduces_f32_vs_u8,
        "reduces_actual_file_vs_upload": reduces_vs_upload,
        "reduces_actual_file_vs_processed_png": reduces_vs_proc_png,
        "note": (
            "Estimated mathematical compression counts matrix scalars k(H + W + 1) per channel vs H × W. "
            "Actual file-size compression compares real encoded byte sizes; lossless PNG often differs sharply from JPEG/WebP uploads."
        ),
    }

    result = {
        "algorithm": "image_compression",
        "method": "svd",
        "method_label": "General-Purpose Truncated SVD",
        "mode": "live",
        "equation": "A ≈ Uₖ Σₖ Vₖᵀ",
        "dimensions": {
            "original_upload": {"width": decoded.orig_width, "height": decoded.orig_height, "mode": decoded.orig_mode, "format": decoded.orig_format},
            "processed": {"width": w, "height": h, "channels": channels, "mode": "L" if decoded.is_grayscale else "RGB"},
            "reconstructed": {"width": w, "height": h, "channels": channels, "mode": "L" if decoded.is_grayscale else "RGB"},
            "was_resized": decoded.was_resized,
            "dimensions_preserved": True,
        },
        "rank": {
            "selected": k,
            "max_possible": max_possible,
            "original_matrix_rank": svd_info["original_matrix_rank"],
            "channel_ranks": svd_info["channel_ranks"],
            "break_even_rank": break_even_rank,
            "rank_reduction_pct": base_metrics.feature_reduction_pct(max_possible, k),
        },
        "metrics": {
            **unclipped_metrics,
            "retained_energy": svd_info["retained_energy"],
            "retained_energy_label": "Retained singular-value energy (Frobenius norm²)",
            "retained_energy_per_channel": svd_info["retained_energy_per_channel"],
            "pixels_clipped_for_display": pixels_clipped,
            "total_values": int(recon.size),
            "error_display_max": err_max,
            "error_mean": err_mean,
            "error_p95": err_p95,
        },
        "metrics_display_clipped": {
            **clipped_metrics,
            "label": "Calculated after clipping reconstruction to [0, 1] (display range only).",
        },
        "storage": storage,
        "images": {
            "original_display": _data_uri_bytes(orig_png),
            "model_input": None,
            "reconstruction": _data_uri_bytes(recon_png),
            "reconstruction_download_png": _data_uri_bytes(recon_png),
            "error_heatmap": _data_uri_bytes(heat_png),
            "error_scale_note": (
                "Per-pixel absolute error (mean across R, G, B channels), scaled to this image's max error."
                if not decoded.is_grayscale
                else "Per-pixel absolute error, scaled to this image's max error."
            ),
            "is_grayscale": decoded.is_grayscale,
        },
        "spectrum": svd_info["spectrum"],
        "recommendation": recommendation,
        "timing": {
            "decode_seconds": round(t_decode, 4),
            "compute_seconds": round(t_comp, 4),
            "encode_seconds": round(t_enc, 4),
            "total_seconds": round(time.perf_counter() - t_start, 4),
        },
        "params": {
            "method": "svd",
            "rank": k,
            "mode": params.mode,
            "target_energy": recommendation["target_energy_pct"],
            "compute_dtype": svd_info["compute_dtype"],
            "aspect_pad": False,
            "invert": False,
            "profile": cfg.profile,
            "max_image_dimension": cfg.max_image_dimension,
        },
        "notes": notes,
    }
    result["interpretation"] = interpret_image_compression(result)
    return result, warns


# ------------------------------------------------------------------ Method A: Fashion-MNIST PCA
def _preprocess_for_fashion_pca(decoded: DecodedImage, *, aspect_pad: bool, invert: bool) -> np.ndarray:
    """Convert decoded image to a clean 28x28 grayscale float32 vector in [0, 1]."""
    arr_u8 = to_uint8_display(decoded.array01, 1.0)
    pil_gray = Image.fromarray(arr_u8, mode="L" if decoded.is_grayscale else "RGB").convert("L")
    if aspect_pad:
        w, h = pil_gray.size
        side = max(w, h)
        # Estimate border background luminance so padding blends smoothly.
        g_arr = np.asarray(pil_gray, dtype=np.uint8)
        border = np.concatenate([g_arr[0, :], g_arr[-1, :], g_arr[:, 0], g_arr[:, -1]])
        bg_val = int(np.median(border))
        canvas = Image.new("L", (side, side), bg_val)
        canvas.paste(pil_gray, ((side - w) // 2, (side - h) // 2))
        pil_gray = canvas
    small = pil_gray.resize((28, 28), Image.Resampling.LANCZOS)
    x = np.asarray(small, dtype=np.float32) / 255.0
    if invert:
        x = 1.0 - x
    return x


def _run_fashion_pca(decoded: DecodedImage, params: CompressionParams, cfg: Config, t_decode: float, t_start: float) -> tuple[dict[str, Any], list[str]]:
    model = load_fashion_model(cfg)
    max_k = model.pca.n_components
    if params.rank > max_k:
        raise ValidationError(
            f"Requested principal components k={params.rank} exceeds the fitted Fashion-MNIST PCA limit ({max_k}).",
            field="rank",
            code="invalid_rank",
        )
    k = params.rank
    warns = list(decoded.warnings)
    notes = list(decoded.notes)
    warns.append(
        "Fashion-MNIST PCA was trained only on 5,000 centered 28 × 28 grayscale clothing images (bright garments on dark backgrounds). "
        "It is NOT suitable for general-purpose photographs (people, animals, buildings, vehicles or nature scenes). "
        "No class prediction is performed on uploaded images."
    )

    t_comp0 = time.perf_counter()
    x_2d = _preprocess_for_fashion_pca(decoded, aspect_pad=params.aspect_pad, invert=params.invert)
    x_flat = x_2d.reshape(1, 784)
    z = model.pca.transform(x_flat, k)
    x_hat_flat = model.pca.inverse_transform(z, k)
    x_hat_2d = x_hat_flat.reshape(28, 28).astype(np.float64)
    x_ref_2d = x_2d.astype(np.float64)
    t_comp = time.perf_counter() - t_comp0

    unclipped_metrics = _image_error_metrics(x_ref_2d, x_hat_2d)
    clipped_metrics = _image_error_metrics(x_ref_2d, np.clip(x_hat_2d, 0.0, 1.0))
    pixels_clipped = int(np.sum((x_hat_2d < 0.0) | (x_hat_2d > 1.0)))
    cum_var = float(np.cumsum(model.pca.explained_variance_ratio)[k - 1])

    t_enc0 = time.perf_counter()
    orig_preview_u8 = to_uint8_display(decoded.array01, 1.0)
    orig_preview_png = encode_png(orig_preview_u8, scale=1, compress_level=6)
    input_u8 = to_uint8_display(x_ref_2d, 1.0)
    recon_u8 = to_uint8_display(x_hat_2d, 1.0)
    heat_rgb, err_max, err_mean, err_p95 = _error_heatmap_stats(x_ref_2d, x_hat_2d)

    input_display_png = encode_png(input_u8, scale=_FASHION_DISPLAY_SCALE, compress_level=6)
    recon_native_png = encode_png(recon_u8, scale=1, compress_level=6)
    recon_display_png = encode_png(recon_u8, scale=_FASHION_DISPLAY_SCALE, compress_level=6)
    input_native_png = encode_png(input_u8, scale=1, compress_level=6)
    heat_display_png = encode_png(heat_rgb, scale=_FASHION_DISPLAY_SCALE, compress_level=6)
    t_enc = time.perf_counter() - t_enc0

    orig_scalars = 784
    latent_scalars = k
    scalar_ratio = orig_scalars / latent_scalars
    scalar_change_pct = (1.0 - latent_scalars / orig_scalars) * 100.0
    notes.append(
        "Quality metrics compare the unclipped 28 × 28 PCA reconstruction against the 28 × 28 grayscale model input "
        "(NOT against the full-resolution uploaded photo). Retained variance is the training-set variance of the fitted Fashion-MNIST PCA model."
    )
    notes.append(
        "Compressed latent representation counts only the k coefficient values per image; it excludes the shared PCA mean vector "
        "and component matrix (which are only amortized when compressing many images with the same model)."
    )
    if params.aspect_pad:
        notes.append("Image was square-padded with its median border luminance before resizing to 28 × 28.")
    if params.invert:
        notes.append("Brightness was inverted (1 - x) to resemble Fashion-MNIST's bright-on-dark polarity.")

    storage = {
        "original_upload_bytes": decoded.upload_bytes,
        "processed_png_bytes": len(input_native_png),
        "reconstructed_png_bytes": len(recon_native_png),
        "original_scalars": orig_scalars,
        "low_rank_scalars": latent_scalars,
        "formula": f"{k} PCA coefficients vs 784 model-input pixels (excludes shared fitted basis)",
        "original_uint8_bytes": 784,
        "original_float32_bytes": 784 * 4,
        "low_rank_float32_bytes": latent_scalars * 4,
        "low_rank_float16_bytes": latent_scalars * 2,
        "estimated_scalar_ratio": scalar_ratio,
        "estimated_scalar_change_pct": scalar_change_pct,
        "estimated_float32_vs_uint8_ratio": 784 / (latent_scalars * 4),
        "actual_png_vs_upload_ratio": decoded.upload_bytes / len(recon_native_png) if len(recon_native_png) else None,
        "actual_png_vs_processed_png_ratio": len(input_native_png) / len(recon_native_png) if len(recon_native_png) else None,
        "reduces_scalar_count": latent_scalars < orig_scalars,
        "reduces_vs_uint8_as_float32": (latent_scalars * 4) < 784,
        "reduces_actual_file_vs_upload": len(recon_native_png) < decoded.upload_bytes,
        "reduces_actual_file_vs_processed_png": len(recon_native_png) < len(input_native_png),
        "note": (
            "The reconstructed PNG size is the native 28 × 28 model output. "
            "The low-rank scalar estimate counts only the k latent coefficients and excludes the precomputed PCA basis."
        ),
    }

    result = {
        "algorithm": "image_compression",
        "method": "fashion_pca",
        "method_label": "Fashion-MNIST PCA Reconstruction",
        "mode": "live",
        "equation": "z = (x − μ) Vₖᵀ ,   x̂ = z Vₖ + μ",
        "dimensions": {
            "original_upload": {"width": decoded.orig_width, "height": decoded.orig_height, "mode": decoded.orig_mode, "format": decoded.orig_format},
            "processed": {"width": 28, "height": 28, "channels": 1, "mode": "L"},
            "reconstructed": {"width": 28, "height": 28, "channels": 1, "mode": "L"},
            "was_resized": True,
            "dimensions_preserved": False,
        },
        "rank": {
            "selected": k,
            "max_possible": max_k,
            "original_matrix_rank": None,
            "channel_ranks": None,
            "break_even_rank": None,
            "rank_reduction_pct": base_metrics.feature_reduction_pct(784, k),
        },
        "metrics": {
            **unclipped_metrics,
            "retained_energy": cum_var,
            "retained_energy_label": "Fashion-MNIST training-set explained variance",
            "retained_energy_per_channel": None,
            "pixels_clipped_for_display": pixels_clipped,
            "total_values": 784,
            "error_display_max": err_max,
            "error_mean": err_mean,
            "error_p95": err_p95,
        },
        "metrics_display_clipped": {
            **clipped_metrics,
            "label": "Calculated after clipping reconstruction to [0, 1] (display range only).",
        },
        "storage": storage,
        "images": {
            "original_display": _data_uri_bytes(orig_preview_png),
            "model_input": _data_uri_bytes(input_display_png),
            "reconstruction": _data_uri_bytes(recon_display_png),
            "reconstruction_download_png": _data_uri_bytes(recon_native_png),
            "error_heatmap": _data_uri_bytes(heat_display_png),
            "error_scale_note": "Per-pixel absolute error on the 28 × 28 grayscale grid, scaled to this image's max error.",
            "is_grayscale": True,
        },
        "spectrum": None,
        "model_info": {
            "dataset": "Fashion-MNIST (precomputed PCA model)",
            "fit_samples": model.meta.get("fit_samples"),
            "max_components": max_k,
            "features": 784,
            "suitability_warning": "Trained only on 28 × 28 grayscale clothing items; unsuitable for general photographs.",
        },
        "timing": {
            "decode_seconds": round(t_decode, 4),
            "compute_seconds": round(t_comp, 4),
            "encode_seconds": round(t_enc, 4),
            "total_seconds": round(time.perf_counter() - t_start, 4),
        },
        "params": {
            "method": "fashion_pca",
            "rank": k,
            "mode": "manual",
            "target_energy": None,
            "aspect_pad": params.aspect_pad,
            "invert": params.invert,
            "profile": cfg.profile,
            "max_image_dimension": cfg.max_image_dimension,
        },
        "notes": notes,
    }
    result["interpretation"] = interpret_image_compression(result)
    return result, warns


# ------------------------------------------------------------------ public entry points
def compress_image(filename: str | None, raw: bytes, params: CompressionParams, cfg: Config) -> tuple[dict[str, Any], list[str]]:
    t_start = time.perf_counter()
    t_dec0 = time.perf_counter()
    decoded = decode_and_validate_image(filename, raw, cfg, resize_to_max=(params.method == "svd"))
    t_decode = time.perf_counter() - t_dec0
    if params.method == "fashion_pca":
        return _run_fashion_pca(decoded, params, cfg, t_decode, t_start)
    return _run_svd(decoded, params, cfg, t_decode, t_start)


def export_compressed_npz(filename: str | None, raw: bytes, params: CompressionParams, cfg: Config) -> tuple[bytes, str]:
    """Return a pickle-free ``.npz`` archive of the low-rank factors (SVD) or latent vector (Fashion PCA)."""
    decoded = decode_and_validate_image(filename, raw, cfg, resize_to_max=(params.method == "svd"))
    buf = io.BytesIO()
    if params.method == "fashion_pca":
        model = load_fashion_model(cfg)
        if params.rank > model.pca.n_components:
            raise ValidationError(
                f"Requested principal components k={params.rank} exceeds {model.pca.n_components}.",
                field="rank",
                code="invalid_rank",
            )
        x_2d = _preprocess_for_fashion_pca(decoded, aspect_pad=params.aspect_pad, invert=params.invert)
        z = model.pca.transform(x_2d.reshape(1, 784), params.rank).astype(np.float32)
        np.savez_compressed(
            buf,
            method=np.array("fashion_pca"),
            coefficients=z,
            k=np.int32(params.rank),
            aspect_pad=np.bool_(params.aspect_pad),
            invert=np.bool_(params.invert),
            input_shape=np.array([28, 28], dtype=np.int32),
        )
        return buf.getvalue(), f"dimenlab_fashion_pca_k{params.rank}.npz"

    max_possible = min(decoded.proc_height, decoded.proc_width)
    if params.rank > max_possible:
        raise ValidationError(
            f"Requested rank k={params.rank} exceeds max possible rank {max_possible}.",
            field="rank",
            code="invalid_rank",
        )
    _recon, factors, _info = _run_svd_core(decoded.array01, params.rank)
    payload: dict[str, Any] = {
        "method": np.array("svd"),
        "rank": np.int32(params.rank),
        "height": np.int32(decoded.proc_height),
        "width": np.int32(decoded.proc_width),
        "is_grayscale": np.bool_(decoded.is_grayscale),
    }
    if decoded.is_grayscale:
        u, s, vt = factors[0]
        payload.update(U=u, S=s, Vt=vt)
    else:
        for ch_name, (u, s, vt) in zip(("R", "G", "B"), factors):
            payload[f"U_{ch_name}"] = u
            payload[f"S_{ch_name}"] = s
            payload[f"Vt_{ch_name}"] = vt
    np.savez_compressed(buf, **payload)
    return buf.getvalue(), f"dimenlab_svd_rank{params.rank}.npz"
