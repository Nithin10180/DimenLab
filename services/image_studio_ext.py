"""Extended Image Compression Studio services for DimenLab v2.0.0.

Provides four self-contained capabilities without external AI APIs or heavy dependencies:

* ``compare_image_ranks``   — Single-SVD multi-rank gallery + error/energy/size curves.
* ``compare_pca_and_svd``   — Fair 28×28 grayscale comparison of Fashion-MNIST PCA vs SVD.
* ``compress_to_target_size`` — Bounded quality-search JPEG/WebP target-size codec compression.
* ``apply_image_utility``   — Lightweight format conversion, grayscale, resize, EXIF orient & metadata strip.

Security & memory:
* Target-size and utility paths stay in 8-bit ``uint8`` pixel buffers (never allocating
  multi-hundred-MB ``float64`` arrays for large camera photos).
* All outputs are metadata-free (no EXIF, ICC profile, comments, or text chunks).
* User images are never written to disk, cached, or logged.
"""
from __future__ import annotations

import base64
import io
import math
import time
import warnings as py_warnings
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from config import Config
from services import image_compression as ic
from services.interpretation import interpret_target_size
from services.reconstruction import load_fashion_model
from utils.errors import PayloadTooLargeError, UnsupportedMediaError, ValidationError
from utils.image_utils import encode_png, to_uint8_display
from utils.validators import get_bool, get_choice, get_float, get_int

DEFAULT_GALLERY_RANKS = (5, 10, 20, 50, 100, 150, 200)
TARGET_FORMATS = ("jpeg", "webp")
UTILITY_FORMATS = ("png", "jpeg", "webp")
RESIZE_MODES = ("none", "dimensions", "percent")
MIN_TARGET_BYTES = 5 * 1024
MAX_TARGET_BYTES = 10 * 1024 * 1024
_RESIZE_SCALES = (0.85, 0.72, 0.60, 0.50, 0.40, 0.30, 0.22, 0.16)
_MIN_RESIZE_SIDE = 32
_MAX_EXACT_METRIC_PIXELS = 1_200_000
_MAX_PREVIEW_DIM = 512
_MAX_UTILITY_DIM_RENDER = 2048
_MAX_UTILITY_DIM_LOCAL = 4096


def _data_uri(raw: bytes, mime: str) -> str:
    return f"data:{mime};base64," + base64.b64encode(raw).decode("ascii")


def _fmt_bytes(n: int) -> str:
    if n < 1024:
        return f"{n} B"
    if n < 1024 * 1024:
        return f"{n / 1024:.1f} KB"
    return f"{n / (1024 * 1024):.2f} MB"


def _strip_pil_image(im: Image.Image) -> Image.Image:
    """Create a fresh PIL Image carrying only raw pixels (zero EXIF / ICC / info metadata)."""
    return Image.frombytes(im.mode, im.size, im.tobytes())


def _has_alpha_channel(im: Image.Image, orig_mode: str) -> bool:
    return (
        orig_mode in {"RGBA", "RGBa", "LA", "La", "PA"}
        or im.mode in {"RGBA", "LA"}
        or (orig_mode == "P" and "transparency" in im.info)
    )


def _decode_to_pil_u8(
    filename: str | None,
    raw: bytes,
    cfg: Config,
    *,
    preserve_alpha: bool = False,
) -> tuple[Image.Image, dict[str, Any], list[str], list[str]]:
    """Validate and decode an uploaded image straight to a clean 8-bit PIL image (memory-safe)."""
    name = (filename or "").strip()
    ext = Path(name).suffix.lower()
    if ext in ic.SVG_EXTENSIONS:
        raise UnsupportedMediaError(
            "SVG is a vector XML format and cannot be processed as a pixel matrix. Export it as PNG, WebP or JPG first.",
            code="unsupported_file_type",
            field="file",
        )
    if ext and ext not in ic.ALLOWED_EXTENSIONS and ext not in ic.HEIF_EXTENSIONS:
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
    ic._check_magic(raw)

    is_heif = ext in ic.HEIF_EXTENSIONS or ic._is_heif_magic(raw)
    if is_heif and not ic._ensure_heif_plugin():
        raise UnsupportedMediaError(
            "HEIC/HEIF photos require the optional 'pillow-heif' package (pip install pillow-heif) on this server, or convert the image to JPG, PNG or WebP first.",
            code="heif_not_supported",
            field="file",
        )

    expected_format = ic.ALLOWED_EXTENSIONS.get(ext) if ext else None
    if ext in ic.HEIF_EXTENSIONS:
        expected_format = "HEIF"
    warns: list[str] = []
    notes: list[str] = []

    def _open_checked() -> Image.Image:
        with py_warnings.catch_warnings():
            py_warnings.simplefilter("error", Image.DecompressionBombWarning)
            try:
                return Image.open(io.BytesIO(raw), formats=ic._SAFE_OPEN_FORMATS)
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

    # Pass 1: verify header & limits before pixel allocation.
    im_check = _open_checked()
    try:
        actual_format = (im_check.format or "").upper()
        if actual_format not in ic.ALLOWED_FORMATS:
            raise UnsupportedMediaError(
                f"Image format '{actual_format or 'unknown'}' is not in the safe raster allowlist.",
                code="unsupported_image_content",
                field="file",
            )
        if expected_format and not ic._formats_match(expected_format, actual_format):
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

    # Pass 2: pixel decode + EXIF orient + clean copy.
    im = _open_checked()
    try:
        actual_format = (im.format or "").upper()
        n_frames = int(getattr(im, "n_frames", 1))
        if n_frames > 1:
            im.seek(0)
            warns.append(f"Multi-frame image detected ({n_frames} frames); only the first frame was used.")
        orig_mode = im.mode
        has_alpha = _has_alpha_channel(im, orig_mode)
        im.load()
        exif_oriented = False
        try:
            exif_tag = im.getexif().get(274)
            exif_oriented = bool(exif_tag and exif_tag != 1)
            fixed = ImageOps.exif_transpose(im)
            if fixed is not im:
                im.close()
                im = fixed
        except Exception:
            exif_oriented = False
            warns.append("Malformed EXIF orientation metadata was ignored and stripped.")
        if exif_oriented:
            notes.append("Applied EXIF orientation tag so rotated camera photos appear upright.")

        orig_w, orig_h = im.size
        if orig_w * orig_h > cfg.max_image_pixels or max(orig_w, orig_h) > cfg.max_image_raw_dim:
            raise PayloadTooLargeError(
                f"Image dimensions ({orig_w} × {orig_h} px) exceed safety limits.",
                code="image_too_many_pixels",
                field="file",
            )

        is_gray = orig_mode in {"1", "L", "LA", "La", "I", "F"} or orig_mode.startswith("I;16")
        alpha_flattened = False
        if preserve_alpha and has_alpha:
            clean = im.convert("LA" if is_gray else "RGBA")
        elif has_alpha:
            clean = ic._flatten_alpha(im, is_gray)
            alpha_flattened = True
            warns.append("Transparency (alpha channel) was flattened onto a white background before encoding.")
        elif orig_mode.startswith("I;16") or orig_mode in {"I", "F"}:
            clean, is_gray, mode_warns = ic._normalize_to_image(im, orig_mode)
            warns.extend(mode_warns)
        else:
            clean = im.convert("L" if is_gray else "RGB")

        out = _strip_pil_image(clean)
        if clean is not im:
            clean.close()
        notes.append("All source metadata (EXIF, ICC profile, comments, text chunks) was stripped.")
        meta = {
            "orig_width": orig_w,
            "orig_height": orig_h,
            "orig_format": actual_format,
            "orig_mode": orig_mode,
            "is_grayscale": is_gray,
            "has_alpha": has_alpha,
            "alpha_flattened": alpha_flattened,
            "exif_oriented": exif_oriented,
            "upload_bytes": len(raw),
        }
        return out, meta, notes, warns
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


def _thumbnail_png_uri(arr_u8: np.ndarray, max_dim: int) -> str:
    pil = Image.fromarray(arr_u8, mode="L" if arr_u8.ndim == 2 else "RGB")
    if max(pil.size) > max_dim:
        pil.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
    return _data_uri(encode_png(np.asarray(pil, dtype=np.uint8), scale=1, compress_level=6), "image/png")


# ------------------------------------------------------------------ 1. Multi-Rank Gallery
def _parse_gallery_ranks(raw_ranks: Any, max_possible: int, max_count: int) -> list[int]:
    if raw_ranks is None or (isinstance(raw_ranks, str) and not raw_ranks.strip()):
        base = [r for r in DEFAULT_GALLERY_RANKS if 1 <= r < max_possible]
        base.append(max_possible)
        return sorted(set(base))[:max_count]
    if isinstance(raw_ranks, str):
        parts = [p.strip() for p in raw_ranks.split(",") if p.strip()]
    elif isinstance(raw_ranks, list):
        parts = raw_ranks
    else:
        raise ValidationError("'ranks' must be a list or comma-separated string of integers.", field="ranks", code="invalid_ranks")
    out: list[int] = []
    for p in parts:
        try:
            v = int(p)
        except (TypeError, ValueError):
            raise ValidationError(f"Invalid rank value '{p}'.", field="ranks", code="invalid_ranks") from None
        if v < 1 or v > max_possible:
            continue
        out.append(v)
    out = sorted(set(out))
    if not out:
        raise ValidationError(
            f"None of the requested ranks fall within the valid range 1..{max_possible}.",
            field="ranks",
            code="invalid_ranks",
        )
    if len(out) > max_count:
        out = out[: max_count - 1] + [out[-1]]
    return out


def compare_image_ranks(filename: str | None, raw: bytes, cfg: Config, raw_ranks: Any = None) -> tuple[dict[str, Any], list[str]]:
    """Compute SVD ONCE and evaluate multiple valid ranks for side-by-side comparison."""
    t0 = time.perf_counter()
    decoded = ic.decode_and_validate_image(filename, raw, cfg, resize_to_max=True)
    t_decode = time.perf_counter() - t0
    h, w = decoded.proc_height, decoded.proc_width
    channels = 1 if decoded.is_grayscale else 3
    max_possible = min(h, w)
    ranks = _parse_gallery_ranks(raw_ranks, max_possible, cfg.max_gallery_ranks)
    orig_scalars = h * w * channels
    orig_uint8_bytes = orig_scalars
    preview_dim = cfg.max_gallery_preview_dim

    t_svd0 = time.perf_counter()
    decomp = ic.decompose_svd(decoded.array01)
    t_svd = time.perf_counter() - t_svd0

    orig_u8 = to_uint8_display(decoded.array01, 1.0)
    orig_thumb_uri = _thumbnail_png_uri(orig_u8, preview_dim)
    orig_rank = int(max(decomp["channel_ranks"].values())) if decomp["channel_ranks"] else 0

    t_rec0 = time.perf_counter()
    items: list[dict[str, Any]] = []
    for k in ranks:
        recon = ic._reconstruct_from_svd(decomp, k)
        m = ic._image_error_metrics(decoded.array01, recon)
        energy = float(decomp["cum_energy_total"][k - 1])
        lr_scalars = k * (h + w + 1) * channels
        lr_f32_bytes = lr_scalars * 4
        lr_f16_bytes = lr_scalars * 2
        recon_u8 = to_uint8_display(recon, 1.0)
        thumb_uri = _thumbnail_png_uri(recon_u8, preview_dim)
        items.append({
            "rank": k,
            "is_full_rank": k == max_possible,
            "mse": m["mse"],
            "rmse": m["rmse"],
            "psnr_db": m["psnr_db"],
            "psnr_infinite": m["psnr_infinite"],
            "psnr_label": m["psnr_label"],
            "ssim": m["ssim"],
            "retained_energy": energy,
            "retained_energy_pct": round(energy * 100.0, 3),
            "estimated_scalars": lr_scalars,
            "original_scalars": orig_scalars,
            "scalar_ratio": orig_scalars / lr_scalars,
            "reduces_scalar_count": lr_scalars < orig_scalars,
            "low_rank_float32_bytes": lr_f32_bytes,
            "low_rank_float16_bytes": lr_f16_bytes,
            "preview": thumb_uri,
        })
    t_rec = time.perf_counter() - t_rec0
    compute_dtype = decomp["compute_dtype"]
    del decomp

    charts = {
        "ranks": [it["rank"] for it in items],
        "mse": [it["mse"] for it in items],
        "psnr_db": [it["psnr_db"] for it in items],
        "psnr_label": [it["psnr_label"] for it in items],
        "ssim": [it["ssim"] for it in items],
        "retained_energy_pct": [it["retained_energy_pct"] for it in items],
        "estimated_scalars": [it["estimated_scalars"] for it in items],
        "original_scalars": [orig_scalars for _ in items],
        "low_rank_float32_kb": [round(it["low_rank_float32_bytes"] / 1024.0, 2) for it in items],
        "original_uint8_kb": [round(orig_uint8_bytes / 1024.0, 2) for _ in items],
    }

    low, high = items[0], items[-1]
    break_even = int((h * w) // (h + w + 1))
    bal_item = next((it for it in items if it["retained_energy"] >= 0.95), high)
    interpretation = {
        "headline": (
            f"Single SVD decomposed {w}×{h} {'grayscale' if decoded.is_grayscale else 'RGB'} once "
            f"and evaluated {len(items)} ranks from k={low['rank']} to k={high['rank']}."
        ),
        "points": [
            {"topic": "Low vs high rank", "text": f"At k={low['rank']}, MSE is {low['mse']:.6f} ({low['retained_energy_pct']:.2f}% energy, {low['scalar_ratio']:.2f}× scalar ratio). At k={high['rank']}, MSE is {high['mse']:.6g} ({high['psnr_label']})."},
            {"topic": "95% energy milestone", "text": f"Among tested ranks, k={bal_item['rank']} is the first reaching ≥95% energy ({bal_item['retained_energy_pct']:.2f}%, SSIM {bal_item['ssim']:.4f})."},
            {"topic": "Break-even rank", "text": f"Mathematical scalar savings occur strictly below k={break_even}. Ranks above k={break_even} store more scalars than the original pixel grid."},
        ],
        "next_step": "Click any rank card to inspect it in full size or use the synchronized slider to compare a low rank against a higher rank.",
        "technical_explanation": (
            f"The server executed one {compute_dtype} thin SVD (np.linalg.svd(..., full_matrices=False)) and sliced U[:, :k], S[:k], Vt[:k, :] "
            f"for all {len(items)} ranks without repeating the O(min(H,W)²·max(H,W)) factorization. "
            "All MSE/RMSE/PSNR/SSIM metrics were evaluated at full processed resolution before creating bounded thumbnails."
        ),
    }

    warns = list(decoded.warnings)
    notes = list(decoded.notes)
    notes.append(f"SVD ran once in {compute_dtype} and was reused across all {len(items)} rank previews (thumbnails bounded to {preview_dim} px; metrics computed at {w}×{h} px).")
    if not decoded.is_grayscale:
        notes.append("For RGB images, energy is aggregated as total Frobenius norm² across R, G and B channels.")

    return {
        "algorithm": "multi_rank_svd",
        "dimensions": {
            "original_upload": {"width": decoded.orig_width, "height": decoded.orig_height, "format": decoded.orig_format, "mode": decoded.orig_mode},
            "processed": {"width": w, "height": h, "channels": channels, "mode": "L" if decoded.is_grayscale else "RGB"},
            "preview_max_dim": preview_dim,
            "was_resized": decoded.was_resized,
        },
        "rank_summary": {
            "max_possible": max_possible,
            "original_matrix_rank": orig_rank,
            "break_even_rank": break_even,
            "ranks_evaluated": ranks,
            "svd_compute_dtype": compute_dtype,
        },
        "original_preview": orig_thumb_uri,
        "items": items,
        "charts": charts,
        "timing": {
            "decode_seconds": round(t_decode, 4),
            "svd_once_seconds": round(t_svd, 4),
            "reconstruct_all_seconds": round(t_rec, 4),
            "total_seconds": round(time.perf_counter() - t0, 4),
        },
        "interpretation": interpretation,
        "notes": notes,
    }, warns


# ------------------------------------------------------------------ 2. PCA vs SVD (28×28)
def compare_pca_and_svd(
    filename: str | None,
    raw: bytes,
    cfg: Config,
    *,
    k_pca: int = 50,
    r_svd: int = 5,
    aspect_pad: bool = False,
    invert: bool = False,
) -> tuple[dict[str, Any], list[str]]:
    """Fair side-by-side comparison of Fashion-MNIST PCA vs per-image SVD on identical 28×28 pixels."""
    t0 = time.perf_counter()
    decoded = ic.decode_and_validate_image(filename, raw, cfg, resize_to_max=True)
    model = load_fashion_model(cfg)
    max_k = int(model.pca.n_components)
    if k_pca < 1 or k_pca > max_k:
        raise ValidationError(f"k_pca must be between 1 and {max_k}.", field="k_pca", code="invalid_rank")
    if r_svd < 1 or r_svd > 28:
        raise ValidationError("r_svd must be between 1 and 28.", field="r_svd", code="invalid_rank")

    x_2d = ic._preprocess_for_fashion_pca(decoded, aspect_pad=aspect_pad, invert=invert)
    x_ref = x_2d.astype(np.float64)
    x_flat = x_2d.reshape(1, 784)

    # PCA on 28x28
    t_pca0 = time.perf_counter()
    z = model.pca.transform(x_flat, k_pca)
    pca_recon = model.pca.inverse_transform(z, k_pca).reshape(28, 28).astype(np.float64)
    t_pca = time.perf_counter() - t_pca0
    pca_metrics = ic._image_error_metrics(x_ref, pca_recon)
    pca_clipped = ic._image_error_metrics(x_ref, np.clip(pca_recon, 0.0, 1.0))
    pca_train_var = float(np.cumsum(model.pca.explained_variance_ratio)[k_pca - 1])

    # SVD on exact same 28x28
    t_svd0 = time.perf_counter()
    decomp = ic.decompose_svd(x_ref)
    svd_recon = ic._reconstruct_from_svd(decomp, r_svd)
    t_svd = time.perf_counter() - t_svd0
    svd_metrics = ic._image_error_metrics(x_ref, svd_recon)
    svd_clipped = ic._image_error_metrics(x_ref, np.clip(svd_recon, 0.0, 1.0))
    svd_energy = float(decomp["cum_energy_total"][r_svd - 1])
    orig_rank = int(max(decomp["channel_ranks"].values())) if decomp["channel_ranks"] else 0

    # Shared error heatmap scale so visual comparison is fair!
    pca_err = np.abs(x_ref - pca_recon)
    svd_err = np.abs(x_ref - svd_recon)
    shared_max_err = max(float(pca_err.max()), float(svd_err.max()), 1e-6)
    from utils.image_utils import colormap_error
    pca_heat = colormap_error(pca_err / shared_max_err)
    svd_heat = colormap_error(svd_err / shared_max_err)

    scale = ic._FASHION_DISPLAY_SCALE  # 8x -> 224 px crisp nearest-neighbour
    input_uri = _data_uri(encode_png(to_uint8_display(x_ref, 1.0), scale=scale), "image/png")
    pca_uri = _data_uri(encode_png(to_uint8_display(pca_recon, 1.0), scale=scale), "image/png")
    svd_uri = _data_uri(encode_png(to_uint8_display(svd_recon, 1.0), scale=scale), "image/png")
    pca_heat_uri = _data_uri(encode_png(pca_heat, scale=scale), "image/png")
    svd_heat_uri = _data_uri(encode_png(svd_heat, scale=scale), "image/png")

    # Storage accounting (strictly distinguish per-image amortized vs shared model overhead)
    pca_model_full_floats = (1 + max_k) * 784
    pca_model_used_floats = (1 + k_pca) * 784
    svd_scalars = r_svd * (28 + 28 + 1)

    # Matched-storage-budget sweep (r * 57 scalars vs closest PCA k = min(max_k, r * 57))
    matched_budget: list[dict[str, Any]] = []
    for r in (1, 2, 3, 4, 5, 6, 8, 10):
        s_scal = r * 57
        k_match = min(max_k, s_scal)
        zr = model.pca.transform(x_flat, k_match)
        pr = model.pca.inverse_transform(zr, k_match).reshape(28, 28).astype(np.float64)
        sr = ic._reconstruct_from_svd(decomp, r)
        pm = ic._image_error_metrics(x_ref, pr)
        sm = ic._image_error_metrics(x_ref, sr)
        matched_budget.append({
            "svd_rank": r,
            "svd_scalars": s_scal,
            "svd_mse": sm["mse"],
            "svd_psnr_label": sm["psnr_label"],
            "svd_ssim": sm["ssim"],
            "pca_k": k_match,
            "pca_latent_scalars": k_match,
            "pca_mse": pm["mse"],
            "pca_psnr_label": pm["psnr_label"],
            "pca_ssim": pm["ssim"],
            "budget_exact_match": k_match == s_scal,
        })

    same_k_note = (
        f"Equal parameter counts are NOT equal storage budgets: {k_pca} PCA coefficients = {k_pca} per-image scalars "
        f"(excluding the shared {pca_model_used_floats:,}-float basis), whereas rank-{r_svd} SVD stores {svd_scalars} scalars "
        f"(r × (28 + 28 + 1)) with zero external model."
    )
    warns = list(decoded.warnings)
    warns.append(
        "Fashion-MNIST PCA was trained only on 5,000 centered 28 × 28 grayscale clothing items. "
        "It is NOT a general-purpose photograph model; use SVD for arbitrary photos. No class prediction is performed."
    )

    better_mse = "PCA" if pca_metrics["mse"] < svd_metrics["mse"] else ("SVD" if svd_metrics["mse"] < pca_metrics["mse"] else "Tie")
    interpretation = {
        "headline": (
            f"On identical 28×28 pixels: PCA (k={k_pca}, {k_pca} latent floats) MSE={pca_metrics['mse']:.5f} "
            f"vs SVD (r={r_svd}, {svd_scalars} factor floats) MSE={svd_metrics['mse']:.5f}."
        ),
        "points": [
            {"topic": "Per-image storage budget", "text": same_k_note},
            {"topic": "Shared PCA model overhead", "text": f"The precomputed 200-PC Fashion-MNIST model stores {pca_model_full_floats:,} float32 values ({_fmt_bytes(pca_model_full_floats * 4)}), amortized only across many clothing images. SVD requires 0 B of model storage."},
            {"topic": "Error comparison (selected settings)", "text": f"At the chosen settings, {better_mse} has lower MSE on this single 28×28 grid ({'both error heatmaps share the same max-error color scale' if shared_max_err > 0 else 'zero error'})."},
            {"topic": "Domain mismatch caution", "text": "Because PCA borrows basis vectors learned from clothing silhouettes, non-clothing images (faces, scenery, buildings) typically reconstruct much worse per scalar than per-image SVD."},
        ],
        "next_step": "Try matched-budget pairs in the table below (e.g. SVD r=1 [57 floats] vs PCA k=57 [57 latent floats]) to compare fairly, then test a clothing sample vs a nature photo.",
        "technical_explanation": (
            "Dataset-trained PCA centers x using the training mean μ and minimizes expected squared error across the training distribution: z = (x − μ)Vₖᵀ. "
            "Per-image truncated SVD factorizes this single 28×28 matrix A = UΣVᵀ directly with zero centering and zero external basis, "
            "making it globally optimal (Eckart–Young–Mirsky) for one matrix of rank r at cost r(H+W+1). "
            "One SVD rank on a 28×28 grid costs 57 scalars — equal to 57 PCA latent coefficients before counting PCA's shared basis matrix."
        ),
    }

    return {
        "algorithm": "pca_vs_svd",
        "dimensions": {
            "original_upload": {"width": decoded.orig_width, "height": decoded.orig_height, "format": decoded.orig_format},
            "shared_grid": {"width": 28, "height": 28, "pixels": 784, "channels": 1, "mode": "L"},
            "aspect_pad": aspect_pad,
            "invert": invert,
            "original_matrix_rank_28x28": orig_rank,
        },
        "images": {
            "shared_input": input_uri,
            "pca_reconstruction": pca_uri,
            "svd_reconstruction": svd_uri,
            "pca_error_heatmap": pca_heat_uri,
            "svd_error_heatmap": svd_heat_uri,
            "shared_error_max": shared_max_err,
            "error_scale_note": f"Both heatmaps use the same color scale (0 to {shared_max_err:.4f} abs error in [0, 1] space).",
        },
        "pca": {
            "k": k_pca,
            "max_k": max_k,
            "latent_scalars": k_pca,
            "latent_float32_bytes": k_pca * 4,
            "shared_model_used_scalars": pca_model_used_floats,
            "shared_model_used_float32_bytes": pca_model_used_floats * 4,
            "shared_model_full_scalars": pca_model_full_floats,
            "shared_model_full_float32_bytes": pca_model_full_floats * 4,
            "training_variance_retained": pca_train_var,
            "metrics": pca_metrics,
            "metrics_display_clipped": pca_clipped,
            "compute_seconds": round(t_pca, 4),
            "model_fit_samples": model.meta.get("fit_samples"),
        },
        "svd": {
            "rank": r_svd,
            "max_rank": 28,
            "factor_scalars": svd_scalars,
            "factor_float32_bytes": svd_scalars * 4,
            "model_overhead_bytes": 0,
            "retained_energy": svd_energy,
            "metrics": svd_metrics,
            "metrics_display_clipped": svd_clipped,
            "compute_seconds": round(t_svd, 4),
        },
        "matched_budget": matched_budget,
        "interpretation": interpretation,
        "timing": {"total_seconds": round(time.perf_counter() - t0, 4)},
        "notes": [
            "Both PCA and SVD operated on the exact same 28 × 28 grayscale pixel matrix.",
            same_k_note,
            "All error metrics are unclipped in [0, 1] pixel space.",
        ],
    }, warns


# ------------------------------------------------------------------ 3. Target File Size Compression
def _encode_codec(im: Image.Image, fmt: str, quality: int) -> bytes:
    buf = io.BytesIO()
    if fmt == "jpeg":
        src = im if im.mode in {"RGB", "L"} else im.convert("RGB")
        src.save(buf, format="JPEG", quality=int(quality), optimize=True, subsampling=2 if src.mode == "RGB" else -1)
    else:
        src = im if im.mode in {"RGB", "RGBA", "L", "LA"} else im.convert("RGB")
        src.save(buf, format="WEBP", quality=int(quality), method=4)
    return buf.getvalue()


def _codec_metrics_vs_pil(ref_pil: Image.Image, enc_bytes: bytes) -> tuple[dict[str, Any], str]:
    """Compare decoded codec output against the same-resolution reference cleanly and cheaply."""
    with Image.open(io.BytesIO(enc_bytes)) as dec:
        dec.load()
        target_mode = "L" if ref_pil.mode == "L" else "RGB"
        ref_cmp = ref_pil if ref_pil.mode == target_mode else ref_pil.convert(target_mode)
        dec_cmp = dec if dec.mode == target_mode else dec.convert(target_mode)
        w, h = ref_cmp.size
        if w * h <= _MAX_EXACT_METRIC_PIXELS:
            r_arr = np.asarray(ref_cmp, dtype=np.float64) / 255.0
            d_arr = np.asarray(dec_cmp, dtype=np.float64) / 255.0
            return ic._image_error_metrics(r_arr, d_arr), f"Exact same-resolution metrics ({w}×{h} px)."

        # Chunked exact MSE/RMSE/PSNR in float32 to avoid allocating a full-res float64 copy.
        r_u8 = np.asarray(ref_cmp, dtype=np.uint8)
        d_u8 = np.asarray(dec_cmp, dtype=np.uint8)
        sq_sum = 0.0
        n_vals = r_u8.size
        for y0 in range(0, h, 256):
            y1 = min(h, y0 + 256)
            diff = r_u8[y0:y1].astype(np.float32) - d_u8[y0:y1].astype(np.float32)
            sq_sum += float(np.sum(diff * diff, dtype=np.float64))
        mse = sq_sum / (n_vals * (255.0 ** 2))
        rmse = math.sqrt(mse)
        psnr_db, psnr_inf, psnr_label = ic._psnr_from_mse(mse, 1.0)
        # SSIM on a bounded 512 px thumbnail so RAM stays low on multi-megapixel uploads.
        r_th = ref_cmp.copy()
        d_th = dec_cmp.copy()
        r_th.thumbnail((512, 512), Image.Resampling.LANCZOS)
        d_th.thumbnail((512, 512), Image.Resampling.LANCZOS)
        ssim = ic.compute_ssim(np.asarray(r_th, dtype=np.float64) / 255.0, np.asarray(d_th, dtype=np.float64) / 255.0, 1.0)
        return (
            {
                "mse": mse,
                "rmse": rmse,
                "mse_255_scale": mse * (255.0 ** 2),
                "rmse_255_scale": rmse * 255.0,
                "psnr_db": psnr_db,
                "psnr_infinite": psnr_inf,
                "psnr_label": psnr_label,
                "ssim": ssim,
                "perfect_reconstruction": psnr_inf,
            },
            f"MSE/RMSE/PSNR computed exactly at full resolution ({w}×{h} px, chunked); SSIM computed on a {r_th.size[0]}×{r_th.size[1]} px preview to protect server memory.",
        )


def _search_quality(im: Image.Image, fmt: str, target_bytes: int) -> tuple[bytes | None, int | None, bytes, int, int]:
    """Bounded binary search over quality in [5, 95] (<=9 encodes). Returns (best_under_b, best_under_q, smallest_b, smallest_q, attempts)."""
    attempts = 0
    # Check max quality first.
    hi_b = _encode_codec(im, fmt, 95)
    attempts += 1
    if len(hi_b) <= target_bytes:
        return hi_b, 95, hi_b, 95, attempts

    # Check min quality next.
    lo_b = _encode_codec(im, fmt, 5)
    attempts += 1
    if len(lo_b) > target_bytes:
        return None, None, lo_b, 5, attempts

    lo, hi = 5, 95
    best_b, best_q = lo_b, 5
    while lo + 1 < hi and attempts < 9:
        mid = (lo + hi) // 2
        b = _encode_codec(im, fmt, mid)
        attempts += 1
        if len(b) <= target_bytes:
            best_b, best_q = b, mid
            lo = mid
        else:
            hi = mid
    return best_b, best_q, lo_b, 5, attempts


def parse_target_size_params(raw: dict[str, Any]) -> dict[str, Any]:
    fmt = get_choice(raw, "output_format", "jpeg", TARGET_FORMATS)
    allow_resize = get_bool(raw, "allow_resize", False)
    if "target_bytes" in raw and str(raw.get("target_bytes")).strip() != "":
        target_bytes = get_int(raw, "target_bytes", 100 * 1024, MIN_TARGET_BYTES, MAX_TARGET_BYTES)
    elif "target_kb" in raw and str(raw.get("target_kb")).strip() != "":
        kb = get_float(raw, "target_kb", 100.0, 5.0, 10240.0)
        target_bytes = int(round(kb * 1024))
    else:
        target_bytes = 100 * 1024
    return {"output_format": fmt, "target_bytes": target_bytes, "allow_resize": allow_resize}


def compress_to_target_size(
    filename: str | None,
    raw: bytes,
    cfg: Config,
    *,
    target_bytes: int,
    output_format: str = "jpeg",
    allow_resize: bool = False,
) -> tuple[dict[str, Any], list[str]]:
    if output_format not in TARGET_FORMATS:
        raise ValidationError("Output format must be 'jpeg' or 'webp'.", field="output_format", code="invalid_choice")
    if target_bytes < MIN_TARGET_BYTES or target_bytes > MAX_TARGET_BYTES:
        raise ValidationError(
            f"Target size must be between {MIN_TARGET_BYTES // 1024} KB and {MAX_TARGET_BYTES // (1024 * 1024)} MB.",
            field="target_bytes",
            code="invalid_target",
        )
    t0 = time.perf_counter()
    # JPEG has no alpha channel; WebP supports alpha so preserve it for WebP only.
    pil_orig, meta, notes, warns = _decode_to_pil_u8(filename, raw, cfg, preserve_alpha=(output_format == "webp"))
    orig_w, orig_h = meta["orig_width"], meta["orig_height"]
    orig_bytes = meta["upload_bytes"]

    total_attempts = 0
    best_bytes, best_q, smallest_bytes, smallest_q, att = _search_quality(pil_orig, output_format, target_bytes)
    total_attempts += att
    out_pil = pil_orig
    was_resized = False

    if best_bytes is None and allow_resize:
        for scale in _RESIZE_SCALES:
            nw = max(1, int(round(orig_w * scale)))
            nh = max(1, int(round(orig_h * scale)))
            if min(nw, nh) < _MIN_RESIZE_SIDE:
                break
            cand = pil_orig.resize((nw, nh), Image.Resampling.LANCZOS)
            b_ok, q_ok, b_sm, q_sm, att2 = _search_quality(cand, output_format, target_bytes)
            total_attempts += att2
            if b_ok is not None:
                best_bytes, best_q = b_ok, q_ok
                out_pil = cand
                was_resized = True
                break
            if len(b_sm) < len(smallest_bytes):
                smallest_bytes, smallest_q = b_sm, q_sm
                if out_pil is not pil_orig:
                    out_pil.close()
                out_pil = cand
                was_resized = True
            else:
                cand.close()

    achieved = best_bytes is not None
    final_bytes = best_bytes if achieved else smallest_bytes
    final_q = best_q if achieved else smallest_q
    out_w, out_h = out_pil.size
    out_size = len(final_bytes)
    reduction_pct = (1.0 - (out_size / orig_bytes)) * 100.0 if orig_bytes > 0 else 0.0

    if not achieved:
        if allow_resize:
            warns.append(
                f"Target {_fmt_bytes(target_bytes)} could not be met even at quality={final_q} and {out_w}×{out_h} px. "
                f"Returned the smallest output produced ({_fmt_bytes(out_size)})."
            )
        else:
            warns.append(
                f"Target {_fmt_bytes(target_bytes)} could not be met at full resolution ({orig_w}×{orig_h} px) using quality search alone "
                f"(minimum quality=5 gave {_fmt_bytes(out_size)}). Enable 'Allow resolution reduction' or raise the target size."
            )
    elif was_resized:
        notes.append(
            f"Resolution was proportionally reduced from {orig_w}×{orig_h} px to {out_w}×{out_h} px (with your consent) "
            f"to meet the {_fmt_bytes(target_bytes)} target."
        )
    if out_size > orig_bytes:
        notes.append(
            f"Encoded output ({_fmt_bytes(out_size)}) is LARGER than the original upload ({_fmt_bytes(orig_bytes)}). "
            "Pick a smaller target size or keep the original file."
        )

    metrics, metrics_note = _codec_metrics_vs_pil(out_pil, final_bytes)

    # Bounded preview for UI (separate from full downloadable bytes).
    with Image.open(io.BytesIO(final_bytes)) as dec_prev:
        dec_prev.load()
        p_copy = dec_prev.copy()
    if max(p_copy.size) > _MAX_PREVIEW_DIM:
        p_copy.thumbnail((_MAX_PREVIEW_DIM, _MAX_PREVIEW_DIM), Image.Resampling.LANCZOS)
    prev_mime = "image/jpeg" if output_format == "jpeg" else "image/webp"
    prev_bytes = _encode_codec(p_copy, output_format, final_q) if (out_w > _MAX_PREVIEW_DIM or out_h > _MAX_PREVIEW_DIM) else final_bytes
    p_copy.close()

    ext = "jpg" if output_format == "jpeg" else "webp"
    out_filename = f"dimenlab_target_{max(1, round(out_size / 1024))}kb.{ext}"

    if out_pil is not pil_orig:
        out_pil.close()
    pil_orig.close()

    result = {
        "algorithm": "target_file_size",
        "method_label": f"Target File Size ({output_format.upper()} Codec)",
        "original_bytes": orig_bytes,
        "target_bytes": target_bytes,
        "output_bytes": out_size,
        "reduction_pct": round(reduction_pct, 2),
        "target_achieved": achieved,
        "output_format": output_format,
        "quality_used": int(final_q),
        "search_attempts": total_attempts,
        "was_resized": was_resized,
        "allow_resize": allow_resize,
        "original_dimensions": {"width": orig_w, "height": orig_h, "format": meta["orig_format"], "mode": meta["orig_mode"]},
        "output_dimensions": {"width": out_w, "height": out_h},
        "metrics": metrics,
        "metrics_note": metrics_note,
        "filename": out_filename,
        "download_data_uri": _data_uri(final_bytes, prev_mime),
        "preview_data_uri": _data_uri(prev_bytes, prev_mime),
        "timing": {"total_seconds": round(time.perf_counter() - t0, 4)},
        "notes": notes + [
            "This mode uses lossy codec compression (JPEG/WebP), NOT mathematical SVD low-rank approximation.",
            "All EXIF, ICC profile, comments, and ancillary metadata were stripped from the downloaded file.",
        ],
    }
    result["interpretation"] = interpret_target_size(result)
    return result, warns


# ------------------------------------------------------------------ 4. Image Utilities
def parse_utility_params(raw: dict[str, Any], cfg: Config) -> dict[str, Any]:
    fmt = get_choice(raw, "output_format", "png", UTILITY_FORMATS)
    grayscale = get_bool(raw, "grayscale", False)
    resize_mode = get_choice(raw, "resize_mode", "none", RESIZE_MODES)
    maintain_aspect = get_bool(raw, "maintain_aspect", True)
    quality = get_int(raw, "quality", 88, 10, 100)
    max_side = _MAX_UTILITY_DIM_LOCAL if cfg.profile == "local" else _MAX_UTILITY_DIM_RENDER

    width: int | None = None
    height: int | None = None
    percent: float | None = None
    if resize_mode == "dimensions":
        rw = raw.get("width")
        rh = raw.get("height")
        if rw is not None and str(rw).strip() != "":
            width = get_int({"width": rw}, "width", 1, 16, max_side)
        if rh is not None and str(rh).strip() != "":
            height = get_int({"height": rh}, "height", 1, 16, max_side)
        if width is None and height is None:
            raise ValidationError("Provide target width, height, or both for dimension resizing.", field="width", code="invalid_dimensions")
        if not maintain_aspect and (width is None or height is None):
            raise ValidationError("Provide both width and height when 'Maintain aspect ratio' is turned off.", field="height", code="invalid_dimensions")
    elif resize_mode == "percent":
        percent = get_float(raw, "percent", 100.0, 5.0, 200.0)

    return {
        "output_format": fmt,
        "grayscale": grayscale,
        "resize_mode": resize_mode,
        "width": width,
        "height": height,
        "percent": percent,
        "maintain_aspect": maintain_aspect,
        "quality": quality,
        "max_side": max_side,
    }


def apply_image_utility(
    filename: str | None,
    raw: bytes,
    cfg: Config,
    params: dict[str, Any],
) -> tuple[dict[str, Any], list[str]]:
    t0 = time.perf_counter()
    fmt = params["output_format"]
    preserve_alpha = fmt in {"png", "webp"} and not params["grayscale"]
    pil, meta, notes, warns = _decode_to_pil_u8(filename, raw, cfg, preserve_alpha=preserve_alpha)
    orig_w, orig_h = meta["orig_width"], meta["orig_height"]
    max_side = params["max_side"]

    if params["grayscale"]:
        if pil.mode in {"RGBA", "LA"}:
            pil = ic._flatten_alpha(pil, True)
            warns.append("Alpha channel was flattened onto white while converting to grayscale.")
        else:
            pil = pil.convert("L")
        notes.append("Converted image to single-channel 8-bit grayscale (L).")

    rm = params["resize_mode"]
    out_w, out_h = pil.size
    if rm == "dimensions":
        tw, th = params["width"], params["height"]
        if params["maintain_aspect"]:
            if tw and th:
                ratio = min(tw / orig_w, th / orig_h)
                out_w = max(1, int(round(orig_w * ratio)))
                out_h = max(1, int(round(orig_h * ratio)))
            elif tw:
                out_w = tw
                out_h = max(1, int(round(orig_h * (tw / orig_w))))
            else:
                out_h = th  # type: ignore[assignment]
                out_w = max(1, int(round(orig_w * (out_h / orig_h))))
        else:
            out_w, out_h = int(tw), int(th)  # type: ignore[arg-type]
        if max(out_w, out_h) > max_side:
            raise ValidationError(
                f"Requested output dimensions ({out_w}×{out_h} px) exceed the {max_side} px safety cap on the '{cfg.profile}' profile.",
                field="width",
                code="invalid_dimensions",
            )
    elif rm == "percent":
        scale = float(params["percent"]) / 100.0
        out_w = max(1, int(round(orig_w * scale)))
        out_h = max(1, int(round(orig_h * scale)))
        if max(out_w, out_h) > max_side:
            raise ValidationError(
                f"Scaled dimensions ({out_w}×{out_h} px) exceed the {max_side} px safety cap on the '{cfg.profile}' profile.",
                field="percent",
                code="invalid_dimensions",
            )

    was_resized = (out_w, out_h) != (orig_w, orig_h)
    if was_resized:
        pil = pil.resize((out_w, out_h), Image.Resampling.LANCZOS)
        notes.append(f"Resized from {orig_w}×{orig_h} px to {out_w}×{out_h} px (Lanczos filter).")

    buf = io.BytesIO()
    if fmt == "png":
        pil.save(buf, format="PNG", compress_level=6)
        mime, ext = "image/png", "png"
    elif fmt == "jpeg":
        src = pil if pil.mode in {"RGB", "L"} else pil.convert("RGB")
        src.save(buf, format="JPEG", quality=int(params["quality"]), optimize=True, subsampling=2 if src.mode == "RGB" else -1)
        mime, ext = "image/jpeg", "jpg"
    else:
        src = pil if pil.mode in {"RGB", "RGBA", "L", "LA"} else pil.convert("RGB")
        src.save(buf, format="WEBP", quality=int(params["quality"]), method=4)
        mime, ext = "image/webp", "webp"
    out_bytes = buf.getvalue()

    # Build bounded preview URI
    prev = pil.copy()
    if max(prev.size) > _MAX_PREVIEW_DIM:
        prev.thumbnail((_MAX_PREVIEW_DIM, _MAX_PREVIEW_DIM), Image.Resampling.LANCZOS)
    pbuf = io.BytesIO()
    prev.save(pbuf, format="PNG", compress_level=6)
    prev_uri = _data_uri(pbuf.getvalue(), "image/png")
    prev.close()
    pil.close()

    stem = f"dimenlab_{out_w}x{out_h}"
    if params["grayscale"]:
        stem += "_gray"
    out_filename = f"{stem}.{ext}"
    reduction_pct = (1.0 - len(out_bytes) / meta["upload_bytes"]) * 100.0 if meta["upload_bytes"] > 0 else 0.0

    return {
        "algorithm": "image_utility",
        "original_bytes": meta["upload_bytes"],
        "output_bytes": len(out_bytes),
        "reduction_pct": round(reduction_pct, 2),
        "original_format": meta["orig_format"],
        "output_format": fmt.upper(),
        "original_mode": meta["orig_mode"],
        "output_mode": "L" if params["grayscale"] else ("RGBA" if preserve_alpha and meta["has_alpha"] else ("L" if meta["is_grayscale"] else "RGB")),
        "original_dimensions": {"width": orig_w, "height": orig_h},
        "output_dimensions": {"width": out_w, "height": out_h},
        "was_resized": was_resized,
        "exif_oriented": meta["exif_oriented"],
        "alpha_flattened": meta["alpha_flattened"],
        "metadata_stripped": True,
        "filename": out_filename,
        "download_data_uri": _data_uri(out_bytes, mime),
        "preview_data_uri": prev_uri,
        "timing": {"total_seconds": round(time.perf_counter() - t0, 4)},
        "notes": notes,
    }, warns
