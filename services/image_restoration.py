"""Image Restoration, Enhancement, Denoising & Upscaling engine for DimenLab v3.0.0.

Implemented purely on the existing core stack (NumPy, SciPy, Pillow) — zero
PyTorch, TensorFlow, OpenCV, or external AI APIs required in the Render build.

Provides:
* **Diagnostics** (``analyze_image``): brightness, contrast, dynamic range,
  Sobel edge strength, variance of Laplacian (sharpness indicator), Immerkaer
  noise estimate, color cast & clipped pixel percentages.
* **Deblurring**: Gaussian / motion PSFs, reflect-padded Wiener deconvolution,
  Richardson-Lucy deconvolution, unsharp masking, controlled Sobel-gated edge
  sharpening, and bounded presets (mild, moderate, strong, motion, document, auto).
* **Denoising**: Gaussian, Median, vectorized Bilateral, and bounded Non-Local Means.
* **Color & Low-Light**: exposure, brightness, contrast, gamma, shadows, highlights,
  luminance histogram equalization, tiled bilinear CLAHE, gray-world white balance,
  and luma-preserving saturation.
* **Old Photo & Document Presets**: faded-photo recovery and document cleanup with
  optional manual 4-corner perspective correction (DLT homography) and adaptive
  thresholding. Never invents text or facial details.
* **Upscaling**: Bicubic / Lanczos interpolation (1.5x, 2x, 3x, 4x, custom) with
  optional mild sharpening and explicit disclaimer that interpolation does not
  recover missing ground-truth detail.
* **One-Click Auto Enhance**: deterministic rule-based analyzer applying only
  needed conservative steps and explaining what was applied vs skipped.
* **Synthetic Degradation Lab**: clean bundled sample → synthetic Gaussian or
  motion blur (+ optional noise) → restore → full-reference MSE / PSNR / SSIM
  comparison proving whether restoration improved against the clean reference.

Privacy & memory:
* Decodes safely in RAM via ``image_studio_ext._decode_to_pil_u8`` (same format,
  decompression-bomb, EXIF orient, and metadata-strip pipeline).
* Processes in ``float32`` arrays to keep peak RSS low on 512 MB hosts.
* Explicitly warns if input was downscaled to ``cfg.max_restore_dimension`` and
  never reports PSNR/SSIM/MSE against a blurry user upload as proof of recovery.
"""
from __future__ import annotations

import base64
import importlib.util
import io
import math
import time
from typing import Any

import numpy as np
from PIL import Image
from scipy.ndimage import convolve, gaussian_filter, map_coordinates, median_filter, sobel, uniform_filter

from config import Config
from services import ai_restoration
from services import image_compression as ic
from services import image_studio_ext as ext
from utils.errors import PayloadTooLargeError, ValidationError
from utils.image_utils import colormap_error, encode_png
from utils.validators import get_bool, get_choice, get_float, get_int

OUTPUT_FORMATS = ("png", "jpeg", "webp")
CLARITY_MODES = ("natural", "balanced", "strong", "ai")
BLUR_TYPES = ("gaussian", "motion")
DEBLUR_METHODS = ("wiener", "richardson_lucy", "unsharp", "edge_sharpen")
DEBLUR_PRESETS = ("none", "mild_blur", "moderate_blur", "strong_blur", "motion_blur", "document_blur", "auto")
DENOISE_METHODS = ("none", "gaussian", "median", "bilateral", "nlm")
DENOISE_PRESETS = ("none", "low", "medium", "high")
UPSCALE_METHODS = ("bicubic", "lanczos")
UPSCALE_SCALES = ("1", "1.5", "2", "3", "4", "custom")


def capabilities(cfg: Config) -> dict[str, Any]:
    """Report supported operations and whether optional neural SR / AI restoration are installed."""
    ai_info = ai_restoration.ai_status()
    return {
        "conventional_methods": {
            "clarity": list(CLARITY_MODES),
            "deblur": list(DEBLUR_METHODS),
            "deblur_presets": list(DEBLUR_PRESETS),
            "denoise": list(DENOISE_METHODS),
            "upscale": list(UPSCALE_METHODS),
            "document_perspective": True,
            "clahe": True,
            "auto_enhance": True,
        },
        "ai_restoration": ai_info,
        "neural_super_resolution": {
            "available": bool(ai_info["upscale_4x_available"]),
            "note": (
                "Optional local ONNX AI restoration (NAFNet MIT / Real-ESRGAN general-x4v3 BSD-3-Clause) is NOT installed "
                "on this lightweight Render build to keep startup fast and RAM under 512 MB. "
                "Classical blind masked Wiener ('Restore Clarity: Natural/Balanced/Strong') and Bicubic/Lanczos upscaling are active."
                if not (ai_info["available"] or ai_info["upscale_4x_available"])
                else "Optional local ONNX CPU AI models detected and ready."
            ),
            "license_note": "NAFNet (MIT License) and Real-ESRGAN general-x4v3 (BSD-3-Clause). Install locally via pip install -r requirements-ai.txt.",
        },
        "limits": {
            "max_restore_dimension": cfg.max_restore_dimension,
            "max_output_pixels": cfg.max_output_pixels,
            "max_restore_iterations": cfg.max_restore_iterations,
            "max_batch_images": cfg.max_batch_images,
            "max_processing_seconds": cfg.max_processing_seconds,
            "max_image_upload_bytes": cfg.max_image_upload_bytes,
        },
    }


def _to_luma(arr: np.ndarray) -> np.ndarray:
    if arr.ndim == 2:
        return arr
    return (0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]).astype(np.float32)


def _clip01(arr: np.ndarray) -> np.ndarray:
    return np.clip(arr, 0.0, 1.0).astype(np.float32, copy=False)


def _check_budget(t_start: float, cfg: Config) -> None:
    if time.perf_counter() - t_start > cfg.max_processing_seconds:
        raise ValidationError(
            f"Processing exceeded the {cfg.max_processing_seconds}s safety time limit on the '{cfg.profile}' profile. "
            "Reduce iterations, window size, or image resolution.",
            code="processing_timeout",
        )


def _encode_output_bytes(arr01: np.ndarray, fmt: str, quality: int = 92, alpha: np.ndarray | None = None) -> tuple[bytes, str, str]:
    u8 = np.clip(np.rint(arr01 * 255.0), 0, 255).astype(np.uint8)
    if u8.ndim == 2:
        if alpha is not None and fmt in {"png", "webp"}:
            pil = Image.fromarray(np.dstack([u8, alpha]), mode="LA")
        else:
            pil = Image.fromarray(u8, mode="L")
    else:
        if alpha is not None and fmt in {"png", "webp"}:
            pil = Image.fromarray(np.dstack([u8, alpha]), mode="RGBA")
        else:
            pil = Image.fromarray(u8, mode="RGB")

    buf = io.BytesIO()
    if fmt == "jpeg":
        src = pil if pil.mode in {"RGB", "L"} else pil.convert("RGB")
        src.save(buf, format="JPEG", quality=int(max(10, min(100, quality))), optimize=True, subsampling=2 if src.mode == "RGB" else -1)
        mime, ext_s = "image/jpeg", "jpg"
    elif fmt == "webp":
        pil.save(buf, format="WEBP", quality=int(max(10, min(100, quality))), method=4)
        mime, ext_s = "image/webp", "webp"
    else:
        pil.save(buf, format="PNG", compress_level=6)
        mime, ext_s = "image/png", "png"
    pil.close()
    return buf.getvalue(), mime, ext_s


def _data_uri(raw: bytes, mime: str) -> str:
    return f"data:{mime};base64," + base64.b64encode(raw).decode("ascii")


def _fmt_bytes(n: int) -> str:
    if n < 1024:
        return f"{n} B"
    if n < 1024 * 1024:
        return f"{n / 1024:.1f} KB"
    return f"{n / (1024 * 1024):.2f} MB"


# ------------------------------------------------------------------ 1. Diagnostics
def analyze_image(arr01: np.ndarray) -> dict[str, Any]:
    """Compute genuine no-reference image statistics in [0, 1] float32 space."""
    arr = _clip01(arr01)
    h, w = arr.shape[:2]
    is_gray = arr.ndim == 2
    luma = _to_luma(arr)

    brightness = float(np.mean(luma))
    contrast = float(np.std(luma))
    p05, p95 = float(np.percentile(luma, 5)), float(np.percentile(luma, 95))
    dyn_range = p95 - p05
    dark_clip = float(np.mean(luma <= 0.02)) * 100.0
    bright_clip = float(np.mean(luma >= 0.98)) * 100.0

    # Sobel edge strength (normalized magnitude)
    gx = sobel(luma, axis=1, mode="reflect") / 4.0
    gy = sobel(luma, axis=0, mode="reflect") / 4.0
    grad_mag = np.hypot(gx, gy)
    edge_strength = float(np.mean(grad_mag))

    # Variance of discrete Laplacian (classic sharpness indicator; NOT accuracy)
    lap_kernel = np.array([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    lap = convolve(luma, lap_kernel, mode="reflect")
    lap_var = float(np.var(lap))

    # Immerkaer (1996) fast noise estimator using 3x3 high-pass mask
    if h >= 6 and w >= 6:
        nk = np.array([[1.0, -2.0, 1.0], [-2.0, 4.0, -2.0], [1.0, -2.0, 1.0]], dtype=np.float32)
        nresp = convolve(luma, nk, mode="reflect")[1:-1, 1:-1]
        sigma_noise = float(np.mean(np.abs(nresp)) * math.sqrt(math.pi / 2.0) / 6.0)
        # Discount pure sharp edge energy using median absolute deviation for cleaner noise estimate
        mad_noise = float(np.median(np.abs(nresp)) * 1.4826 / 6.0)
        est_noise = min(sigma_noise, mad_noise * 1.35)
    else:
        est_noise = 0.0

    if is_gray:
        color_dist = {"is_grayscale": True, "mean_rgb": None, "mean_saturation": 0.0, "color_cast_strength": 0.0}
    else:
        means = [float(np.mean(arr[:, :, c])) for c in range(3)]
        cmax = np.max(arr, axis=2)
        cmin = np.min(arr, axis=2)
        sat = np.where(cmax > 1e-5, (cmax - cmin) / np.maximum(cmax, 1e-5), 0.0)
        avg_m = sum(means) / 3.0
        cast = max(abs(m - avg_m) for m in means) / max(avg_m, 1e-4)
        color_dist = {
            "is_grayscale": False,
            "mean_rgb": [round(m, 4) for m in means],
            "mean_saturation": round(float(np.mean(sat)), 4),
            "color_cast_strength": round(float(cast), 4),
        }

    # Heuristic blur bucket (transparently derived from Laplacian variance)
    if contrast < 0.01:
        blur_level = "flat"
    elif lap_var < 0.0022:
        blur_level = "strong"
    elif lap_var < 0.0065:
        blur_level = "moderate"
    elif lap_var < 0.014:
        blur_level = "mild"
    else:
        blur_level = "sharp"

    return {
        "width": int(w),
        "height": int(h),
        "channels": 1 if is_gray else 3,
        "megapixels": round((w * h) / 1_000_000.0, 3),
        "brightness": round(brightness, 4),
        "contrast": round(contrast, 4),
        "dynamic_range": round(dyn_range, 4),
        "dark_clipped_pct": round(dark_clip, 2),
        "bright_clipped_pct": round(bright_clip, 2),
        "edge_strength": round(edge_strength, 5),
        "laplacian_variance": round(lap_var, 6),
        "estimated_noise": round(est_noise, 5),
        "estimated_blur_level": blur_level,
        "color_distribution": color_dist,
    }


# ------------------------------------------------------------------ 2. PSFs & Deblurring
def gaussian_psf(size: int, sigma: float) -> np.ndarray:
    k = max(3, int(size) | 1)
    s = max(0.35, float(sigma))
    ax = np.arange(-(k // 2), k // 2 + 1, dtype=np.float32)
    xx, yy = np.meshgrid(ax, ax)
    ker = np.exp(-(xx * xx + yy * yy) / (2.0 * s * s))
    total = float(ker.sum())
    return (ker / total).astype(np.float32) if total > 0 else ker


def motion_psf(length: int, angle_deg: float) -> np.ndarray:
    L = max(3, min(41, int(length)))
    # Odd canvas large enough to hold rotated line cleanly
    k = L if L % 2 == 1 else L + 1
    ker = np.zeros((k, k), dtype=np.float32)
    c = (k - 1) / 2.0
    rad = math.radians(float(angle_deg))
    dx, dy = math.cos(rad), math.sin(rad)
    # Supersample along the segment for smooth anti-aliased linear PSF
    steps = L * 8
    ts = np.linspace(-(L - 1) / 2.0, (L - 1) / 2.0, steps)
    for t in ts:
        x = c + t * dx
        y = c + t * dy
        ix, iy = int(math.floor(x)), int(math.floor(y))
        fx, fy = x - ix, y - iy
        for ox, wx in ((0, 1.0 - fx), (1, fx)):
            for oy, wy in ((0, 1.0 - fy), (1, fy)):
                px, py = ix + ox, iy + oy
                if 0 <= px < k and 0 <= py < k:
                    ker[py, px] += wx * wy
    total = float(ker.sum())
    if total <= 0:
        ker[k // 2, k // 2] = 1.0
        return ker
    return (ker / total).astype(np.float32)


def _psf_to_otf(psf: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    h, w = shape
    kh, kw = psf.shape
    pad = np.zeros((h, w), dtype=np.float32)
    pad[:kh, :kw] = psf
    pad = np.roll(pad, -(kh // 2), axis=0)
    pad = np.roll(pad, -(kw // 2), axis=1)
    return np.fft.rfft2(pad)


def _apply_per_channel(arr: np.ndarray, fn) -> np.ndarray:
    if arr.ndim == 2:
        return fn(arr)
    return np.stack([fn(arr[:, :, c]) for c in range(arr.shape[2])], axis=2)


def _wiener_2d(ch: np.ndarray, psf: np.ndarray, reg: float) -> np.ndarray:
    kh, kw = psf.shape
    pad = max(kh, kw)
    padded = np.pad(ch, pad, mode="reflect")
    H = _psf_to_otf(psf, padded.shape)
    G = np.fft.rfft2(padded)
    lam = max(1e-5, float(reg))
    F = (np.conj(H) / (np.abs(H) ** 2 + lam)) * G
    out = np.fft.irfft2(F, s=padded.shape).astype(np.float32)
    return out[pad:-pad, pad:-pad]


def _rl_2d(ch: np.ndarray, psf: np.ndarray, iterations: int, reg: float, t_start: float, cfg: Config) -> np.ndarray:
    eps = max(1e-5, float(reg) * 0.05)
    psf_flip = psf[::-1, ::-1]
    u = np.clip(ch, eps, 1.0).astype(np.float32, copy=True)
    obs = np.clip(ch, 0.0, 1.0).astype(np.float32, copy=False)
    for _ in range(iterations):
        _check_budget(t_start, cfg)
        conv = convolve(u, psf, mode="reflect")
        ratio = obs / np.maximum(conv, eps)
        u = np.clip(u * convolve(ratio, psf_flip, mode="reflect"), 0.0, 1.2)
    return u


def _unsharp_mask(arr: np.ndarray, radius: float, amount: float, threshold: float = 0.0) -> np.ndarray:
    r = max(0.3, min(12.0, float(radius)))
    a = max(0.0, min(3.5, float(amount)))
    blurred = _apply_per_channel(arr, lambda c: gaussian_filter(c, sigma=r, mode="reflect"))
    diff = arr - blurred
    if threshold > 0.0:
        mask = np.abs(diff) >= threshold
        diff = np.where(mask, diff, 0.0)
    return _clip01(arr + a * diff)


def _controlled_edge_sharpen(arr: np.ndarray, amount: float, radius: float = 1.2) -> np.ndarray:
    """Sobel-gradient-gated sharpening: sharpens real edges while leaving flat noisy regions untouched."""
    luma = _to_luma(arr)
    mag = np.hypot(sobel(luma, axis=1, mode="reflect"), sobel(luma, axis=0, mode="reflect")) / 4.0
    p85 = float(np.percentile(mag, 85)) if mag.size else 1.0
    gate = np.clip(mag / max(p85, 0.04), 0.0, 1.0)
    gate = gaussian_filter(gate, sigma=0.8, mode="reflect")
    blurred = _apply_per_channel(arr, lambda c: gaussian_filter(c, sigma=max(0.4, min(6.0, float(radius))), mode="reflect"))
    hp = arr - blurred
    if arr.ndim == 3:
        gate = gate[:, :, None]
    return _clip01(arr + max(0.0, min(3.0, float(amount))) * gate * hp)


def apply_deblur(arr: np.ndarray, params: dict[str, Any], cfg: Config, t_start: float) -> tuple[np.ndarray, dict[str, Any]]:
    method = get_choice(params, "method", "wiener", DEBLUR_METHODS)
    blur_type = get_choice(params, "blur_type", "gaussian", BLUR_TYPES)
    radius = get_float(params, "blur_radius", 1.4, 0.3, 6.0)
    ksize = get_int(params, "kernel_size", 7, 3, 25)
    if ksize % 2 == 0:
        ksize = min(25, ksize + 1)
    motion_len = get_int(params, "motion_length", 11, 3, 35)
    motion_angle = get_float(params, "motion_angle", 0.0, 0.0, 180.0)
    strength = get_float(params, "strength", 0.85, 0.0, 1.0)
    reg = get_float(params, "regularization", 0.015, 0.0005, 0.5)
    iters = get_int(params, "iterations", min(10, cfg.max_restore_iterations), 1, cfg.max_restore_iterations)
    sharp_amt = get_float(params, "sharpen_strength", 0.8, 0.0, 3.0)

    if method == "unsharp":
        out = _unsharp_mask(arr, radius=radius, amount=sharp_amt, threshold=0.01)
    elif method == "edge_sharpen":
        out = _controlled_edge_sharpen(arr, amount=sharp_amt, radius=radius)
    else:
        psf = gaussian_psf(ksize, radius) if blur_type == "gaussian" else motion_psf(motion_len, motion_angle)
        if method == "wiener":
            rec = _apply_per_channel(arr, lambda c: _wiener_2d(c, psf, reg))
        else:
            rec = _apply_per_channel(arr, lambda c: _rl_2d(c, psf, iters, reg, t_start, cfg))
        rec = _clip01(rec)
        out = _clip01(arr + strength * (rec - arr))
        if sharp_amt > 0.0:
            out = _controlled_edge_sharpen(out, amount=sharp_amt * 0.25, radius=1.0)

    return out, {
        "op": "deblur",
        "method": method,
        "blur_type": blur_type if method in {"wiener", "richardson_lucy"} else None,
        "blur_radius": radius,
        "kernel_size": ksize,
        "motion_length": motion_len if blur_type == "motion" else None,
        "motion_angle": motion_angle if blur_type == "motion" else None,
        "strength": strength,
        "regularization": reg,
        "iterations": iters if method == "richardson_lucy" else None,
        "sharpen_strength": sharp_amt,
    }


def _preset_deblur_params(preset: str, diag: dict[str, Any]) -> dict[str, Any]:
    if preset == "mild_blur":
        return {"method": "unsharp", "blur_radius": 1.1, "sharpen_strength": 0.65, "strength": 0.75}
    if preset == "moderate_blur":
        return {"method": "wiener", "blur_type": "gaussian", "blur_radius": 1.5, "kernel_size": 9, "regularization": 0.02, "strength": 0.85, "sharpen_strength": 0.2}
    if preset == "strong_blur":
        return {"method": "richardson_lucy", "blur_type": "gaussian", "blur_radius": 2.1, "kernel_size": 11, "iterations": 12, "regularization": 0.015, "strength": 0.85, "sharpen_strength": 0.0}
    if preset == "motion_blur":
        return {"method": "wiener", "blur_type": "motion", "motion_length": 13, "motion_angle": 0.0, "regularization": 0.025, "strength": 0.9, "sharpen_strength": 0.1}
    if preset == "document_blur":
        return {"method": "edge_sharpen", "blur_radius": 1.0, "sharpen_strength": 1.1, "strength": 0.9}
    if preset == "auto":
        lv = diag["laplacian_variance"]
        if lv >= 0.014:
            return {"method": "edge_sharpen", "blur_radius": 0.9, "sharpen_strength": 0.15}
        if lv >= 0.0065:
            return {"method": "unsharp", "blur_radius": 1.0, "sharpen_strength": 0.55}
        return {"method": "wiener", "blur_type": "gaussian", "blur_radius": 1.4, "kernel_size": 7, "regularization": 0.03, "strength": 0.7, "sharpen_strength": 0.15}
    return {}


# ------------------------------------------------------------------ 3. Denoising
def _bilateral_filter(arr: np.ndarray, radius: int, sigma_space: float, sigma_color: float) -> np.ndarray:
    r = max(1, min(4, int(radius)))
    ss = max(0.5, float(sigma_space))
    sc = max(0.01, float(sigma_color))
    inv_2ss = 1.0 / (2.0 * ss * ss)
    inv_2sc = 1.0 / (2.0 * sc * sc)

    h, w = arr.shape[:2]
    is_gray = arr.ndim == 2
    padded = np.pad(arr, ((r, r), (r, r)) if is_gray else ((r, r), (r, r), (0, 0)), mode="reflect")
    acc = np.zeros_like(arr, dtype=np.float32)
    wsum = np.zeros((h, w), dtype=np.float32)

    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            ws = math.exp(-(dx * dx + dy * dy) * inv_2ss)
            patch = padded[r + dy : r + dy + h, r + dx : r + dx + w]
            diff = patch - arr
            sq = diff * diff if is_gray else np.sum(diff * diff, axis=2) / 3.0
            wt = np.float32(ws) * np.exp(-sq * inv_2sc)
            acc += patch * (wt if is_gray else wt[:, :, None])
            wsum += wt
    return _clip01(acc / np.maximum(wsum if is_gray else wsum[:, :, None], 1e-6))


def _nlm_filter(arr: np.ndarray, strength: float, patch_r: int = 1, search_r: int = 3, t_start: float = 0.0, cfg: Config | None = None) -> np.ndarray:
    """Fast vectorized Non-Local Means using box-filtered squared patch differences."""
    h_param = max(0.015, float(strength))
    inv_h2 = 1.0 / (2.0 * h_param * h_param)
    pr = max(1, min(2, int(patch_r)))
    sr = max(2, min(4, int(search_r)))
    win = 2 * pr + 1
    h, w = arr.shape[:2]
    is_gray = arr.ndim == 2

    padded = np.pad(arr, ((sr, sr), (sr, sr)) if is_gray else ((sr, sr), (sr, sr), (0, 0)), mode="reflect")
    acc = np.zeros_like(arr, dtype=np.float32)
    wsum = np.zeros((h, w), dtype=np.float32)

    for dy in range(-sr, sr + 1):
        if cfg is not None:
            _check_budget(t_start, cfg)
        for dx in range(-sr, sr + 1):
            if dx == 0 and dy == 0:
                wt = np.ones((h, w), dtype=np.float32)
                acc += arr
                wsum += wt
                continue
            shifted = padded[sr + dy : sr + dy + h, sr + dx : sr + dx + w]
            diff = shifted - arr
            sq = diff * diff if is_gray else np.mean(diff * diff, axis=2)
            dist = uniform_filter(sq, size=win, mode="reflect")
            wt = np.exp(-dist * inv_h2).astype(np.float32)
            acc += shifted * (wt if is_gray else wt[:, :, None])
            wsum += wt
    return _clip01(acc / np.maximum(wsum if is_gray else wsum[:, :, None], 1e-6))


def apply_denoise(arr: np.ndarray, params: dict[str, Any], cfg: Config, t_start: float) -> tuple[np.ndarray, dict[str, Any]]:
    preset = get_choice(params, "preset", "none", DENOISE_PRESETS)
    method = get_choice(params, "method", "bilateral", DENOISE_METHODS)
    strength = get_float(params, "strength", 0.45, 0.0, 1.0)
    if preset == "low":
        strength = 0.25
    elif preset == "medium":
        strength = 0.50
    elif preset == "high":
        strength = 0.80
    if method == "none" or strength <= 0.0:
        return arr, {"op": "denoise", "method": "none", "strength": 0.0}

    if method == "gaussian":
        sigma = 0.4 + strength * 1.8
        out = _apply_per_channel(arr, lambda c: gaussian_filter(c, sigma=sigma, mode="reflect"))
    elif method == "median":
        k = 3 if strength < 0.6 else 5
        out = _apply_per_channel(arr, lambda c: median_filter(c, size=k, mode="reflect"))
    elif method == "bilateral":
        r = 2 if strength < 0.65 else 3
        out = _bilateral_filter(arr, radius=r, sigma_space=1.2 + strength * 1.8, sigma_color=0.04 + strength * 0.14)
    else:  # nlm
        sr = 3 if max(arr.shape[:2]) <= 768 else 2
        out = _nlm_filter(arr, strength=0.03 + strength * 0.14, patch_r=1, search_r=sr, t_start=t_start, cfg=cfg)

    return _clip01(out), {"op": "denoise", "method": method, "preset": preset, "strength": round(strength, 3)}


# ------------------------------------------------------------------ 4. Color & Low-Light
def _rgb_to_ycbcr_01(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 0.5 * r - 0.418688 * g - 0.081312 * b
    return y, cb, cr


def _ycbcr_01_to_rgb(y: np.ndarray, cb: np.ndarray, cr: np.ndarray) -> np.ndarray:
    r = y + 1.402 * cr
    g = y - 0.344136 * cb - 0.714136 * cr
    b = y + 1.772 * cb
    return _clip01(np.stack([r, g, b], axis=2))


def _hist_eq_luma(luma: np.ndarray) -> np.ndarray:
    bins = np.clip(np.rint(luma * 255.0), 0, 255).astype(np.int32)
    hist = np.bincount(bins.ravel(), minlength=256).astype(np.float64)
    cdf = np.cumsum(hist)
    cdf_pos = cdf[cdf > 0]
    if cdf_pos.size == 0 or float(cdf[-1] - cdf_pos[0]) <= 0:
        return luma
    lut = (cdf - cdf_pos[0]) / (cdf[-1] - cdf_pos[0])
    return lut[bins].astype(np.float32)


def _clahe_luma(luma: np.ndarray, tiles: int = 8, clip_limit: float = 2.0) -> np.ndarray:
    """Genuine Contrast Limited Adaptive Histogram Equalization with bilinear tile interpolation."""
    h, w = luma.shape
    t = max(2, min(12, int(tiles)))
    if min(h, w) < t * 8:
        t = max(2, min(h, w) // 8)
    if t < 2:
        return _hist_eq_luma(luma)
    u8 = np.clip(np.rint(luma * 255.0), 0, 255).astype(np.int32)
    th = h / t
    tw = w / t

    luts = np.zeros((t, t, 256), dtype=np.float32)
    for ty in range(t):
        y0, y1 = int(round(ty * th)), int(round((ty + 1) * th))
        for tx in range(t):
            x0, x1 = int(round(tx * tw)), int(round((tx + 1) * tw))
            sub = u8[y0:max(y0 + 1, y1), x0:max(x0 + 1, x1)]
            hist = np.bincount(sub.ravel(), minlength=256).astype(np.float64)
            limit = max(1.0, float(clip_limit) * sub.size / 256.0)
            excess = np.sum(np.maximum(hist - limit, 0.0))
            hist = np.minimum(hist, limit) + (excess / 256.0)
            cdf = np.cumsum(hist)
            lo = cdf[0]
            den = max(cdf[-1] - lo, 1e-9)
            luts[ty, tx] = ((cdf - lo) / den).astype(np.float32)

    # Bilinear interpolation between tile centers
    ys = np.clip((np.arange(h, dtype=np.float32) + 0.5) / th - 0.5, 0.0, t - 1.0001)
    xs = np.clip((np.arange(w, dtype=np.float32) + 0.5) / tw - 0.5, 0.0, t - 1.0001)
    iy0 = np.floor(ys).astype(np.int32)
    ix0 = np.floor(xs).astype(np.int32)
    iy1 = np.minimum(iy0 + 1, t - 1)
    ix1 = np.minimum(ix0 + 1, t - 1)
    wy = (ys - iy0)[:, None]
    wx = (xs - ix0)[None, :]

    # Sample corner LUTs vectorized
    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    v00 = luts[iy0[:, None], ix0[None, :], u8]
    v01 = luts[iy0[:, None], ix1[None, :], u8]
    v10 = luts[iy1[:, None], ix0[None, :], u8]
    v11 = luts[iy1[:, None], ix1[None, :], u8]
    top = v00 * (1.0 - wx) + v01 * wx
    bot = v10 * (1.0 - wx) + v11 * wx
    del yy, xx
    return _clip01(top * (1.0 - wy) + bot * wy)


def apply_color_enhance(arr: np.ndarray, params: dict[str, Any]) -> tuple[np.ndarray, dict[str, Any]]:
    exposure = get_float(params, "exposure", 0.0, -2.0, 2.0)
    brightness = get_float(params, "brightness", 0.0, -0.4, 0.4)
    contrast = get_float(params, "contrast", 1.0, 0.4, 2.0)
    gamma = get_float(params, "gamma", 1.0, 0.4, 2.5)
    shadows = get_float(params, "shadows", 0.0, -0.5, 0.5)
    highlights = get_float(params, "highlights", 0.0, -0.5, 0.5)
    hist_eq = get_float(params, "histogram_eq", 0.0, 0.0, 1.0)
    clahe_amt = get_float(params, "clahe", 0.0, 0.0, 1.0)
    clahe_clip = get_float(params, "clahe_clip", 2.0, 1.0, 5.0)
    wb_amt = get_float(params, "white_balance", 0.0, 0.0, 1.0)
    saturation = get_float(params, "saturation", 1.0, 0.0, 2.0)

    out = arr.astype(np.float32, copy=True)
    # 1. White balance (Gray-world, clamped gains) on RGB
    if wb_amt > 0.0 and out.ndim == 3:
        means = np.array([float(np.mean(out[:, :, c])) for c in range(3)], dtype=np.float32)
        target = float(np.mean(means))
        if target > 0.01:
            gains = np.clip(target / np.maximum(means, 0.01), 0.65, 1.55)
            gains = 1.0 + wb_amt * (gains - 1.0)
            out = _clip01(out * gains[None, None, :])

    # 2. Exposure + brightness
    if abs(exposure) > 1e-4:
        out = _clip01(out * (2.0 ** exposure))
    if abs(brightness) > 1e-4:
        out = _clip01(out + brightness)

    # 3. Gamma (avoid log/power nan)
    if abs(gamma - 1.0) > 1e-4:
        out = _clip01(np.power(np.maximum(out, 0.0), 1.0 / gamma))

    # 4. Shadows & highlights (smooth luminance-weighted toe/shoulder)
    if abs(shadows) > 1e-4 or abs(highlights) > 1e-4:
        luma = _to_luma(out)
        s_mask = np.clip(1.0 - luma * 1.8, 0.0, 1.0) ** 1.6
        h_mask = np.clip((luma - 0.45) * 1.8, 0.0, 1.0) ** 1.6
        delta = shadows * 0.35 * s_mask + highlights * 0.35 * h_mask
        out = _clip01(out + (delta if out.ndim == 2 else delta[:, :, None]))

    # 5. Contrast around midpoint 0.5
    if abs(contrast - 1.0) > 1e-4:
        out = _clip01((out - 0.5) * contrast + 0.5)

    # 6. Luminance Histogram Eq / CLAHE (preserves hue on RGB!)
    if hist_eq > 0.0 or clahe_amt > 0.0:
        if out.ndim == 2:
            if hist_eq > 0.0:
                out = _clip01(out + hist_eq * (_hist_eq_luma(out) - out))
            if clahe_amt > 0.0:
                out = _clip01(out + clahe_amt * (_clahe_luma(out, clip_limit=clahe_clip) - out))
        else:
            y, cb, cr = _rgb_to_ycbcr_01(out)
            y_new = y
            if hist_eq > 0.0:
                y_new = _clip01(y_new + hist_eq * (_hist_eq_luma(y_new) - y_new))
            if clahe_amt > 0.0:
                y_new = _clip01(y_new + clahe_amt * (_clahe_luma(y_new, clip_limit=clahe_clip) - y_new))
            out = _ycbcr_01_to_rgb(y_new, cb, cr)

    # 7. Luma-preserving saturation
    if abs(saturation - 1.0) > 1e-4 and out.ndim == 3:
        luma = _to_luma(out)[:, :, None]
        out = _clip01(luma + saturation * (out - luma))

    return out, {
        "op": "color",
        "exposure": exposure,
        "brightness": brightness,
        "contrast": contrast,
        "gamma": gamma,
        "shadows": shadows,
        "highlights": highlights,
        "histogram_eq": hist_eq,
        "clahe": clahe_amt,
        "white_balance": wb_amt,
        "saturation": saturation,
    }


# ------------------------------------------------------------------ 5. Old Photo & Document
def _solve_homography(src: list[tuple[float, float]], dst: list[tuple[float, float]]) -> np.ndarray:
    """Solve 3x3 homography mapping dst -> src via SVD (for inverse warping)."""
    A = []
    for (xd, yd), (xs, ys) in zip(dst, src):
        A.append([xd, yd, 1, 0, 0, 0, -xs * xd, -xs * yd, -xs])
        A.append([0, 0, 0, xd, yd, 1, -ys * xd, -ys * yd, -ys])
    _, _, vt = np.linalg.svd(np.asarray(A, dtype=np.float64))
    H = vt[-1].reshape(3, 3)
    if abs(H[2, 2]) > 1e-12:
        H = H / H[2, 2]
    return H


def _perspective_warp(arr: np.ndarray, corners_norm: list[list[float]]) -> np.ndarray:
    """Warp quadrilateral defined in normalized [0..1] (TL, TR, BR, BL) to full rectangle."""
    if not isinstance(corners_norm, list) or len(corners_norm) != 4:
        raise ValidationError("Perspective correction needs 4 corner points [TL, TR, BR, BL].", field="corners", code="invalid_corners")
    h, w = arr.shape[:2]
    src = []
    for pt in corners_norm:
        if not isinstance(pt, (list, tuple)) or len(pt) != 2:
            raise ValidationError("Each corner must be [x, y] in [0, 1].", field="corners", code="invalid_corners")
        x = max(0.0, min(1.0, float(pt[0]))) * (w - 1)
        y = max(0.0, min(1.0, float(pt[1]))) * (h - 1)
        src.append((x, y))
    dst = [(0.0, 0.0), (w - 1.0, 0.0), (w - 1.0, h - 1.0), (0.0, h - 1.0)]
    H = _solve_homography(src, dst)
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float64), np.arange(w, dtype=np.float64), indexing="ij")
    den = H[2, 0] * xx + H[2, 1] * yy + H[2, 2]
    den = np.where(np.abs(den) < 1e-8, 1e-8, den)
    sx = (H[0, 0] * xx + H[0, 1] * yy + H[0, 2]) / den
    sy = (H[1, 0] * xx + H[1, 1] * yy + H[1, 2]) / den
    if arr.ndim == 2:
        return _clip01(map_coordinates(arr, [sy, sx], order=1, mode="nearest"))
    return _clip01(np.stack([map_coordinates(arr[:, :, c], [sy, sx], order=1, mode="nearest") for c in range(arr.shape[2])], axis=2))


def apply_preset_old_photo(arr: np.ndarray, params: dict[str, Any]) -> tuple[np.ndarray, dict[str, Any]]:
    den_s = get_float(params, "denoise_strength", 0.35, 0.0, 1.0)
    out = _bilateral_filter(arr, radius=2, sigma_space=1.6, sigma_color=0.06 + 0.08 * den_s) if den_s > 0 else arr
    out, _ = apply_color_enhance(out, {"white_balance": 0.55, "clahe": 0.35, "clahe_clip": 1.8, "contrast": 1.08, "saturation": 1.12})
    out = _controlled_edge_sharpen(out, amount=0.45, radius=1.0)
    return out, {"op": "old_photo", "denoise_strength": den_s}


def apply_preset_document(arr: np.ndarray, params: dict[str, Any]) -> tuple[np.ndarray, dict[str, Any]]:
    adaptive = get_bool(params, "adaptive_threshold", False)
    cleanup = get_float(params, "background_cleanup", 0.75, 0.0, 1.0)
    corners = params.get("corners")
    work = _perspective_warp(arr, corners) if corners else arr
    gray = _to_luma(work)
    if cleanup > 0.0:
        sigma = max(12.0, min(48.0, min(gray.shape) * 0.06))
        bg = gaussian_filter(gray, sigma=sigma, mode="reflect")
        norm = _clip01(gray / np.maximum(bg, 0.15) * 0.94)
        gray = _clip01(gray + cleanup * (norm - gray))
    gray = _clip01((gray - 0.5) * 1.25 + 0.52)
    if adaptive:
        win = max(15, (min(gray.shape) // 24) | 1)
        loc_mean = uniform_filter(gray, size=min(win, 51), mode="reflect")
        gray = np.where(gray > loc_mean - 0.055, 1.0, 0.0).astype(np.float32)
    else:
        gray = _controlled_edge_sharpen(gray, amount=0.55, radius=0.9)
    return gray, {"op": "document", "adaptive_threshold": adaptive, "background_cleanup": cleanup, "perspective_corrected": bool(corners)}


# ------------------------------------------------------------------ 6. Upscaling
def apply_upscale(arr: np.ndarray, params: dict[str, Any], cfg: Config) -> tuple[np.ndarray, dict[str, Any]]:
    h, w = arr.shape[:2]
    method = get_choice(params, "method", "lanczos", UPSCALE_METHODS)
    scale_choice = get_choice(params, "scale", "2", UPSCALE_SCALES)
    sharpen = get_float(params, "sharpen", 0.25, 0.0, 1.5)
    maintain_aspect = get_bool(params, "maintain_aspect", True)

    if scale_choice == "custom":
        tw = get_int(params, "width", w * 2, 16, 8192) if str(params.get("width", "")).strip() != "" else None
        th = get_int(params, "height", h * 2, 16, 8192) if str(params.get("height", "")).strip() != "" else None
        if tw is None and th is None:
            raise ValidationError("Provide target width or height for custom upscaling.", field="width", code="invalid_dimensions")
        if maintain_aspect:
            if tw and th:
                ratio = min(tw / w, th / h)
                nw, nh = max(1, int(round(w * ratio))), max(1, int(round(h * ratio)))
            elif tw:
                nw, nh = tw, max(1, int(round(h * (tw / w))))
            else:
                nh = th  # type: ignore[assignment]
                nw = max(1, int(round(w * (nh / h))))
        else:
            if tw is None or th is None:
                raise ValidationError("Provide both width and height when aspect ratio lock is off.", field="height", code="invalid_dimensions")
            nw, nh = tw, th
    else:
        sf = float(scale_choice)
        nw, nh = max(1, int(round(w * sf))), max(1, int(round(h * sf)))

    if nw * nh > cfg.max_output_pixels:
        raise PayloadTooLargeError(
            f"Requested output {nw}×{nh} ({nw * nh:,} px) exceeds the maximum output pixel limit "
            f"({cfg.max_output_pixels:,} px) on the '{cfg.profile}' profile. Use a smaller scale factor.",
            field="scale",
            code="output_too_large",
        )

    u8 = np.clip(np.rint(arr * 255.0), 0, 255).astype(np.uint8)
    pil = Image.fromarray(u8, mode="L" if arr.ndim == 2 else "RGB")
    resample = Image.Resampling.LANCZOS if method == "lanczos" else Image.Resampling.BICUBIC
    up = pil.resize((nw, nh), resample)
    out = np.asarray(up, dtype=np.float32) / 255.0
    up.close()
    pil.close()
    if sharpen > 0.0:
        out = _controlled_edge_sharpen(out, amount=sharpen, radius=0.9)
    return _clip01(out), {
        "op": "upscale",
        "method": method,
        "scale": scale_choice,
        "output_width": nw,
        "output_height": nh,
        "sharpen": sharpen,
        "interpolation_note": "Conventional interpolation resamples existing pixels and does NOT recover missing true detail.",
    }


# ------------------------------------------------------------------ 7. Auto Enhance Planner
def _denoise_chroma(ch: np.ndarray) -> np.ndarray:
    """Edge-preserving bilateral cleanup on signed Cb/Cr channels ([-0.5, 0.5] shifted safely to [0, 1])."""
    shifted = np.clip(ch + 0.5, 0.0, 1.0).astype(np.float32)
    return _bilateral_filter(shifted, radius=2, sigma_space=1.5, sigma_color=0.035) - 0.5


def compute_subject_mask(luma: np.ndarray, low_pct: float = 60.0, high_pct: float = 92.0) -> np.ndarray:
    """Smooth edge/texture mask protecting flat bokeh, skies & studio backdrops from halo/block amplification."""
    gx = sobel(luma, axis=1, mode="reflect") / 4.0
    gy = sobel(luma, axis=0, mode="reflect") / 4.0
    smooth_mag = gaussian_filter(np.hypot(gx, gy), sigma=3.5, mode="reflect")
    lo = max(0.004, float(np.percentile(smooth_mag, low_pct)) * 0.8)
    hi = max(lo + 0.015, float(np.percentile(smooth_mag, high_pct)))
    return gaussian_filter(np.clip((smooth_mag - lo) / (hi - lo), 0.0, 1.0), sigma=2.5, mode="reflect").astype(np.float32)


def clamp_overshoot(ref_y: np.ndarray, cand_y: np.ndarray, max_ring: float = 0.03, window: int = 3) -> np.ndarray:
    """Anti-ringing clamp suppressing white/dark Gibbs halos beyond local window bounds + tolerance."""
    from scipy.ndimage import maximum_filter, minimum_filter  # noqa: PLC0415

    sz = max(3, int(window) | 1)
    lo = minimum_filter(ref_y, size=sz, mode="reflect") - max_ring
    hi = maximum_filter(ref_y, size=sz, mode="reflect") + max_ring
    return np.clip(cand_y, np.maximum(0.0, lo), np.minimum(1.0, hi)).astype(np.float32)


def estimate_blur_sigma(luma: np.ndarray) -> dict[str, Any]:
    """Blind isotropic Gaussian blur estimate via self-reblur gradient ratio + directional anisotropy check."""
    gx = sobel(luma, axis=1, mode="reflect") / 4.0
    gy = sobel(luma, axis=0, mode="reflect") / 4.0
    mag0 = np.hypot(gx, gy)
    gx_e = float(np.mean(gx * gx))
    gy_e = float(np.mean(gy * gy))
    aniso = gx_e / max(gy_e, 1e-8)
    if float(np.max(mag0)) < 1e-3:
        return {"estimated_sigma": 0.0, "edge_reblur_ratio": 0.0, "anisotropy_ratio": round(aniso, 3), "blur_kind": "flat"}

    thr = float(np.percentile(mag0, 96))
    mask = mag0 >= thr
    reblur = gaussian_filter(luma, sigma=2.0, mode="reflect")
    mag_r = np.hypot(sobel(reblur, axis=1, mode="reflect") / 4.0, sobel(reblur, axis=0, mode="reflect") / 4.0)
    ratio = float(np.mean(mag_r[mask]) / max(float(np.mean(mag0[mask])), 1e-6))
    ratio = min(0.95, max(0.20, ratio))
    est_sigma = float(np.clip(2.0 * ratio / math.sqrt(max(1.0 - ratio * ratio, 1e-4)), 0.7, 3.8))
    blur_kind = "directional_motion" if (aniso > 2.2 or aniso < 0.45) else "isotropic_gaussian"
    return {
        "estimated_sigma": round(est_sigma, 3),
        "edge_reblur_ratio": round(ratio, 4),
        "anisotropy_ratio": round(aniso, 3),
        "blur_kind": blur_kind,
    }


def apply_restore_clarity(arr: np.ndarray, params: dict[str, Any], cfg: Config, t_start: float) -> tuple[np.ndarray, dict[str, Any]]:
    """General-purpose subject-masked, anti-halo blind clarity restoration (natural/balanced/strong/ai)."""
    mode = get_choice(params, "mode", "natural", CLARITY_MODES)
    is_gray = arr.ndim == 2
    if is_gray:
        y = arr.astype(np.float32, copy=False)
        cb = cr = None
    else:
        y, cb, cr = _rgb_to_ycbcr_01(arr)

    blur_est = estimate_blur_sigma(y)
    sigma_est = blur_est["estimated_sigma"]
    if sigma_est <= 0.0:
        return arr, {"op": "clarity", "mode": mode, "blur_estimate": blur_est, "note": "Flat image left unchanged."}

    # Mode tuning verified visually at 100% zoom:
    # natural  = tight 3x3 anti-halo (zero rim halos)
    # balanced = 5x5 envelope + two-scale masked Wiener detail (visibly crisper feathers/eyes/edges)
    # strong   = aggressive 5x5 multi-scale masked Wiener (maximum classical clarity)
    # ai       = 65% Wiener MS 5x5 + 35% OpenCV Zoo NAFNet (MIT ONNX CPU)
    presets = {
        "natural":  (0.88, 0.048, 0.025, 0.10, 0.00, 3),
        "balanced": (1.00, 0.022, 0.042, 0.42, 0.18, 5),
        "strong":   (1.05, 0.016, 0.052, 0.60, 0.28, 5),
        "ai":       (1.00, 0.018, 0.045, 0.55, 0.25, 5),
    }
    sig_mul, lam, max_ring, fine_amt, mid_amt, clamp_win = presets[mode]
    sigma = max(0.8, min(3.2, sigma_est * sig_mul))
    psf = gaussian_psf(min(19, int(round(sigma * 5.5)) | 1), sigma)
    _check_budget(t_start, cfg)

    wy = _wiener_2d(y, psf, lam)
    if fine_amt > 0.0 or mid_amt > 0.0:
        blur_f = gaussian_filter(wy, sigma=0.9, mode="reflect")
        d_fine = wy - blur_f
        d_mid = blur_f - gaussian_filter(wy, sigma=2.4, mode="reflect") if mid_amt > 0.0 else 0.0
        wy = wy + fine_amt * d_fine + mid_amt * d_mid
    wy = clamp_overshoot(y, wy, max_ring=max_ring, window=clamp_win)
    mask = compute_subject_mask(y, low_pct=55.0 if clamp_win >= 5 else 60.0, high_pct=88.0 if clamp_win >= 5 else 92.0)
    y_out = np.clip(y + mask * (wy - y), 0.0, 1.0).astype(np.float32)

    if is_gray:
        cv_out = y_out
    else:
        cv_out = _ycbcr_01_to_rgb(y_out, _denoise_chroma(cb), _denoise_chroma(cr))  # type: ignore[arg-type]

    ai_used = False
    note = (
        f"Subject-masked multi-scale blind Wiener ({mode}, est. σ={sigma_est:.2f} px → used σ={sigma:.2f}, λ={lam}, {clamp_win}×{clamp_win} anti-halo) "
        "with bokeh protection."
    )
    if blur_est["blur_kind"] == "directional_motion":
        note += " Directional blur detected — try Deblur → Motion blur for linear shake."

    if mode == "ai":
        _check_budget(t_start, cfg)
        naf_out = ai_restoration.run_nafnet_deblur(arr, cpu_threads=cfg.cpu_threads)
        # 65/35 blend delivers crisp photographic texture + NAFNet halo-free smoothness
        cv_out = np.clip(0.65 * cv_out + 0.35 * naf_out, 0.0, 1.0).astype(np.float32)
        ai_used = True
        note = "AI Restoration: 65% Multi-Scale Blind Wiener + 35% OpenCV Zoo NAFNet (MIT, ONNX CPU) — crisp subject texture with smooth bokeh."

    return cv_out, {
        "op": "clarity",
        "mode": mode,
        "ai_used": ai_used,
        "blur_estimate": blur_est,
        "sigma_used": round(sigma, 3),
        "regularization": lam,
        "note": note,
    }


def compute_auto_plan(diag: dict[str, Any]) -> tuple[list[dict[str, Any]], list[str], list[str]]:
    """Conservatively pick ONLY needed enhancements from real image measurements."""
    steps: list[dict[str, Any]] = []
    applied: list[str] = []
    skipped: list[str] = []

    if diag["estimated_noise"] >= 0.018:
        str_val = min(0.60, max(0.22, diag["estimated_noise"] * 12.0))
        steps.append({"op": "denoise", "method": "bilateral", "strength": round(str_val, 2)})
        applied.append(f"Mild bilateral denoising (strength {str_val:.2f}) because estimated noise is {diag['estimated_noise']:.4f} (>= 0.018).")
    else:
        skipped.append(f"Denoising skipped (estimated noise {diag['estimated_noise']:.4f} is already low).")

    color_params: dict[str, Any] = {}
    if diag["brightness"] < 0.36:
        color_params["gamma"] = round(min(1.45, 1.0 + (0.38 - diag["brightness"]) * 1.4), 2)
        color_params["shadows"] = 0.22
        applied.append(f"Shadow/gamma lift (gamma {color_params['gamma']}) because mean brightness is low ({diag['brightness']:.3f}).")
    elif diag["brightness"] > 0.78 and diag["bright_clipped_pct"] > 3.0:
        color_params["highlights"] = -0.25
        applied.append(f"Gentle highlight recovery because mean brightness is high ({diag['brightness']:.3f}).")
    else:
        skipped.append(f"Exposure/brightness left unchanged (mean brightness {diag['brightness']:.3f} is balanced).")

    if diag["dynamic_range"] < 0.45 and diag["contrast"] >= 0.01:
        color_params["clahe"] = 0.28
        color_params["clahe_clip"] = 1.6
        applied.append(f"Gentle CLAHE contrast boost (0.28) because p95–p05 dynamic range is narrow ({diag['dynamic_range']:.3f}).")
    else:
        skipped.append(f"Contrast boost skipped (dynamic range {diag['dynamic_range']:.3f} is healthy).")

    # Protect wildlife/golden-hour/foliage bokeh photos: never run gray-world WB when scene saturation is rich!
    cd = diag["color_distribution"]
    if not cd["is_grayscale"] and cd["color_cast_strength"] > 0.25 and cd["mean_saturation"] < 0.42:
        color_params["white_balance"] = 0.30
        applied.append(f"Mild gray-world white balance (0.30) on low-saturation neutral cast ({cd['color_cast_strength']:.3f}).")
    elif not cd["is_grayscale"] and cd["color_cast_strength"] > 0.14:
        skipped.append(f"White balance skipped (rich scene saturation {cd['mean_saturation']:.2f} suggests natural colored lighting or bokeh, not a cast).")
    if color_params:
        steps.append({"op": "color", **color_params})

    # Conservative sharpening / clarity: NEVER sharpen already sharp images!
    lv = diag["laplacian_variance"]
    if diag["estimated_blur_level"] in {"moderate", "strong"} and diag["estimated_noise"] < 0.03:
        steps.append({"op": "clarity", "mode": "natural"})
        applied.append(f"Subject-masked blind clarity restoration ('natural') because Laplacian variance is low ({lv:.5f}, '{diag['estimated_blur_level']}'). Protects bokeh/background.")
    elif diag["estimated_blur_level"] == "mild" and diag["estimated_noise"] < 0.025:
        steps.append({"op": "deblur", "method": "edge_sharpen", "blur_radius": 0.9, "sharpen_strength": 0.35})
        applied.append(f"Light edge-gated sharpening (0.35) for mild softness (Laplacian variance {lv:.5f}).")
    else:
        skipped.append(f"Sharpening skipped (Laplacian variance {lv:.5f} — image is already '{diag['estimated_blur_level']}' or noisy).")

    return steps, applied, skipped


# ------------------------------------------------------------------ 8. Public Pipeline Runner
def _make_filename(primary_op: str, tag: str, w: int, h: int, ext_s: str) -> str:
    safe_op = "".join(ch for ch in primary_op.title().replace(" ", "") if ch.isalnum())[:24] or "Restore"
    safe_tag = "".join(ch for ch in tag if ch.isalnum() or ch in {"_", "-", "."})[:24]
    if safe_tag:
        return f"DimenLab_{safe_op}_{safe_tag}_{w}x{h}.{ext_s}"
    return f"DimenLab_{safe_op}_{w}x{h}.{ext_s}"


def run_restoration(
    filename: str | None,
    raw: bytes,
    cfg: Config,
    *,
    pipeline: list[dict[str, Any]] | None = None,
    auto: bool = False,
    output_format: str = "png",
    quality: int = 92,
) -> tuple[dict[str, Any], list[str]]:
    """Execute one or more restoration/enhancement/upscale steps on an uploaded image."""
    t0 = time.perf_counter()
    fmt = output_format.lower().strip()
    if fmt not in OUTPUT_FORMATS:
        raise ValidationError("Output format must be png, jpeg, or webp.", field="output_format", code="invalid_choice")

    preserve_alpha = fmt in {"png", "webp"}
    pil, meta, notes, warns = ext._decode_to_pil_u8(filename, raw, cfg, preserve_alpha=preserve_alpha)
    orig_w, orig_h = meta["orig_width"], meta["orig_height"]

    # Safely cap working resolution if photo exceeds max_restore_dimension (ALWAYS warn honestly!)
    was_resized = False
    if max(orig_w, orig_h) > cfg.max_restore_dimension:
        pil.thumbnail((cfg.max_restore_dimension, cfg.max_restore_dimension), Image.Resampling.LANCZOS)
        was_resized = True
        warns.append(
            f"Uploaded image ({orig_w}×{orig_h} px) exceeded the safe restoration limit "
            f"({cfg.max_restore_dimension} px on the longest side) on the '{cfg.profile}' profile "
            f"and was resized to {pil.size[0]}×{pil.size[1]} px before processing. "
            "Downloads reflect this processed resolution, not the original upload resolution."
        )

    alpha_u8: np.ndarray | None = None
    if pil.mode in {"RGBA", "LA"}:
        arr_full = np.asarray(pil, dtype=np.uint8)
        alpha_u8 = arr_full[:, :, -1].copy()
        rgb_u8 = arr_full[:, :, 0] if pil.mode == "LA" else arr_full[:, :, :3]
        orig_arr = rgb_u8.astype(np.float32) / 255.0
    else:
        orig_arr = np.asarray(pil, dtype=np.float32) / 255.0
    pil.close()

    before_diag = analyze_image(orig_arr)
    cur = orig_arr.copy()
    applied_records: list[dict[str, Any]] = []
    auto_explanation: dict[str, Any] | None = None

    if auto:
        steps, applied_txt, skipped_txt = compute_auto_plan(before_diag)
        auto_explanation = {
            "label": "Rule-based Auto Enhance (deterministic image statistics — no AI model)",
            "applied": applied_txt,
            "skipped": skipped_txt,
        }
        if not steps:
            notes.append("Image already appears clean and well-exposed; Auto Enhance left pixels unchanged to avoid artifacts.")
    else:
        steps = pipeline if isinstance(pipeline, list) else []
        if len(steps) > 10:
            raise ValidationError("At most 10 chained operations are supported per run.", field="pipeline", code="invalid_pipeline")

    primary_op = "AutoEnhance" if auto else "Enhanced"
    primary_tag = ""
    for step in steps:
        _check_budget(t0, cfg)
        if not isinstance(step, dict):
            raise ValidationError("Each pipeline step must be an object.", field="pipeline", code="invalid_pipeline")
        op = str(step.get("op", "")).strip().lower()
        if op == "clarity":
            cur, rec = apply_restore_clarity(cur, step, cfg, t0)
            applied_records.append(rec)
            primary_op, primary_tag = "Clarity", rec["mode"]
            notes.append(rec["note"])
        elif op == "deblur":
            preset = str(step.get("preset", "none"))
            sp = {**step, **_preset_deblur_params(preset, before_diag)} if preset in DEBLUR_PRESETS and preset != "none" else step
            cur, rec = apply_deblur(cur, sp, cfg, t0)
            applied_records.append(rec)
            primary_op, primary_tag = "Deblur", rec["method"]
            if rec["method"] in {"wiener", "richardson_lucy"}:
                notes.append("Stronger deconvolution settings can introduce ringing halos or amplify sensor noise.")
        elif op == "denoise":
            cur, rec = apply_denoise(cur, step, cfg, t0)
            applied_records.append(rec)
            if rec["method"] != "none":
                primary_op, primary_tag = "Denoise", rec["method"]
        elif op == "color":
            cur, rec = apply_color_enhance(cur, step)
            applied_records.append(rec)
            primary_op, primary_tag = "Enhance", "color"
        elif op == "old_photo":
            cur, rec = apply_preset_old_photo(cur, step)
            applied_records.append(rec)
            primary_op, primary_tag = "OldPhoto", "restore"
        elif op == "document":
            cur, rec = apply_preset_document(cur, step)
            applied_records.append(rec)
            primary_op, primary_tag = "Document", "clean"
            notes.append("Document cleanup adjusts contrast/background only and never invents or replaces unreadable text.")
        elif op == "upscale":
            cur, rec = apply_upscale(cur, step, cfg)
            if alpha_u8 is not None:
                a_im = Image.fromarray(alpha_u8, mode="L").resize((rec["output_width"], rec["output_height"]), Image.Resampling.LANCZOS)
                alpha_u8 = np.asarray(a_im, dtype=np.uint8).copy()
                a_im.close()
            applied_records.append(rec)
            primary_op = "Upscale"
            primary_tag = f"{rec['scale']}x" if rec["scale"] != "custom" else f"{rec['method']}"
            notes.append(rec["interpolation_note"])
        else:
            raise ValidationError(f"Unknown restoration operation '{op}'.", field="pipeline", code="invalid_op")

    after_diag = analyze_image(cur)
    out_h, out_w = cur.shape[:2]

    # Actual final-resolution encoded output bytes
    out_bytes, mime, ext_s = _encode_output_bytes(cur, fmt, quality=quality, alpha=alpha_u8)
    orig_png_bytes, _, _ = _encode_output_bytes(orig_arr, "png", alpha=None)

    # Pixel difference heatmap only when dimensions match (never fake on upscaled images)
    diff_uri: str | None = None
    diff_max = None
    if cur.shape == orig_arr.shape:
        abs_diff = np.abs(cur - orig_arr)
        per_px = abs_diff if abs_diff.ndim == 2 else np.mean(abs_diff, axis=2)
        diff_max = float(np.max(per_px))
        heat = colormap_error(per_px / max(diff_max, 1e-4))
        diff_uri = _data_uri(encode_png(heat, scale=1, compress_level=6), "image/png")

    # Bounded preview URIs (keeps UI snappy without touching download_data_uri!)
    def _preview_uri(a: np.ndarray) -> str:
        u8 = np.clip(np.rint(a * 255.0), 0, 255).astype(np.uint8)
        p = Image.fromarray(u8, mode="L" if a.ndim == 2 else "RGB")
        if max(p.size) > 1024:
            p.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
        b = io.BytesIO()
        p.save(b, format="PNG", compress_level=5)
        p.close()
        return _data_uri(b.getvalue(), "image/png")

    dl_filename = _make_filename(primary_op, primary_tag, out_w, out_h, ext_s)
    elapsed = round(time.perf_counter() - t0, 4)

    result = {
        "algorithm": "image_restoration",
        "filename": dl_filename,
        "output_format": fmt.upper(),
        "output_bytes": len(out_bytes),
        "output_bytes_label": _fmt_bytes(len(out_bytes)),
        "original_upload_bytes": meta["upload_bytes"],
        "dimensions": {
            "original_upload": {"width": orig_w, "height": orig_h, "format": meta["orig_format"], "mode": meta["orig_mode"]},
            "processed_input": {"width": orig_arr.shape[1], "height": orig_arr.shape[0]},
            "output": {"width": out_w, "height": out_h, "channels": 1 if cur.ndim == 2 else 3, "mode": "L" if cur.ndim == 2 else "RGB"},
            "was_resized_for_limit": was_resized,
            "is_final_full_output": True,
        },
        "metrics_before": before_diag,
        "metrics_after": after_diag,
        "full_reference_metrics": None,
        "metric_caveat": (
            "No clean ground-truth reference exists for user-uploaded photos. "
            "PSNR, SSIM and MSE against a blurry input are intentionally NOT reported as proof of restoration quality. "
            "Higher Laplacian variance indicates stronger high-frequency edges — not guaranteed accuracy."
        ),
        "applied_steps": applied_records,
        "auto_enhancement": auto_explanation,
        "images": {
            "original_preview": _data_uri(orig_png_bytes, "image/png") if max(orig_arr.shape[:2]) <= 1024 else _preview_uri(orig_arr),
            "output_preview": _preview_uri(cur) if max(out_h, out_w) > 1024 else _data_uri(out_bytes, mime),
            "download_data_uri": _data_uri(out_bytes, mime),
            "diff_heatmap": diff_uri,
            "diff_max": round(diff_max, 4) if diff_max is not None else None,
        },
        "timing": {"total_seconds": elapsed},
        "notes": notes + ["Source metadata (EXIF, ICC, text chunks) was stripped. Images are processed in RAM and never stored."],
    }
    return result, warns


def analyze_upload(filename: str | None, raw: bytes, cfg: Config) -> tuple[dict[str, Any], list[str]]:
    """Lightweight diagnostic pass for displaying initial image metrics & auto recommendations."""
    pil, meta, _notes, warns = ext._decode_to_pil_u8(filename, raw, cfg, preserve_alpha=False)
    orig_w, orig_h = meta["orig_width"], meta["orig_height"]
    was_resized = False
    if max(orig_w, orig_h) > cfg.max_restore_dimension:
        pil.thumbnail((cfg.max_restore_dimension, cfg.max_restore_dimension), Image.Resampling.LANCZOS)
        was_resized = True
    arr = np.asarray(pil, dtype=np.float32) / 255.0
    pil.close()
    diag = analyze_image(arr)
    steps, applied, skipped = compute_auto_plan(diag)
    return {
        "dimensions": {"original_upload": {"width": orig_w, "height": orig_h, "format": meta["orig_format"], "mode": meta["orig_mode"]}, "was_resized_for_limit": was_resized},
        "upload_bytes": meta["upload_bytes"],
        "diagnostics": diag,
        "recommended_plan": {"steps": steps, "applied": applied, "skipped": skipped},
    }, warns


# ------------------------------------------------------------------ 9. Synthetic Degradation Demo
def run_synthetic_restoration_demo(
    sample_id: str,
    cfg: Config,
    *,
    blur_type: str = "gaussian",
    blur_radius: float = 1.6,
    motion_length: int = 11,
    motion_angle: float = 0.0,
    noise_sigma: float = 0.01,
    restore_method: str = "wiener",
    regularization: float = 0.02,
    iterations: int = 12,
) -> dict[str, Any]:
    """Load a clean bundled sample -> apply synthetic blur/noise -> restore -> full-reference MSE/PSNR/SSIM."""
    t0 = time.perf_counter()
    fname, raw, meta = ic.load_sample_bytes(cfg, sample_id)
    decoded = ic.decode_and_validate_image(fname, raw, cfg, resize_to_max=True)
    clean = decoded.array01.astype(np.float32)

    btype = blur_type if blur_type in BLUR_TYPES else "gaussian"
    rmeth = restore_method if restore_method in DEBLUR_METHODS else "wiener"
    psf = gaussian_psf(9, max(0.5, min(4.0, blur_radius))) if btype == "gaussian" else motion_psf(max(3, min(25, motion_length)), motion_angle)

    degraded = _apply_per_channel(clean, lambda c: convolve(c, psf, mode="reflect"))
    if noise_sigma > 0.0:
        rng = np.random.default_rng(42)
        degraded = degraded + rng.normal(0.0, min(0.08, noise_sigma), degraded.shape).astype(np.float32)
    degraded = _clip01(degraded)

    if rmeth == "wiener":
        restored = _clip01(_apply_per_channel(degraded, lambda c: _wiener_2d(c, psf, regularization)))
    elif rmeth == "richardson_lucy":
        iters = max(1, min(cfg.max_restore_iterations, int(iterations)))
        restored = _clip01(_apply_per_channel(degraded, lambda c: _rl_2d(c, psf, iters, regularization, t0, cfg)))
    elif rmeth == "unsharp":
        restored = _unsharp_mask(degraded, radius=blur_radius, amount=1.2)
    else:
        restored = _controlled_edge_sharpen(degraded, amount=1.2, radius=blur_radius)

    m_deg = ic._image_error_metrics(clean.astype(np.float64), degraded.astype(np.float64))
    m_res = ic._image_error_metrics(clean.astype(np.float64), restored.astype(np.float64))

    psnr_delta = None
    if m_deg["psnr_db"] is not None and m_res["psnr_db"] is not None:
        psnr_delta = round(m_res["psnr_db"] - m_deg["psnr_db"], 3)
    mse_delta = m_res["mse"] - m_deg["mse"]
    ssim_delta = m_res["ssim"] - m_deg["ssim"]
    improved = bool(m_res["mse"] < m_deg["mse"] and (m_res["ssim"] >= m_deg["ssim"] - 1e-4))

    def _uri(a: np.ndarray) -> str:
        b, m, _ = _encode_output_bytes(a, "png")
        return _data_uri(b, m)

    return {
        "algorithm": "synthetic_restoration_demo",
        "sample": {"id": sample_id, "label": meta.get("label", sample_id), "width": clean.shape[1], "height": clean.shape[0]},
        "degradation": {"blur_type": btype, "blur_radius": blur_radius, "motion_length": motion_length, "motion_angle": motion_angle, "noise_sigma": noise_sigma},
        "restoration": {"method": rmeth, "regularization": regularization, "iterations": iterations if rmeth == "richardson_lucy" else None},
        "metrics_degraded_vs_clean": m_deg,
        "metrics_restored_vs_clean": m_res,
        "deltas": {"mse_delta": mse_delta, "psnr_delta_db": psnr_delta, "ssim_delta": round(ssim_delta, 5)},
        "improved": improved,
        "verdict": (
            f"Restoration improved against the clean reference: PSNR {psnr_delta:+.2f} dB, SSIM {ssim_delta:+.4f}, MSE dropped."
            if improved and psnr_delta is not None
            else "Restoration did NOT improve over the degraded input under these settings (try raising regularization λ when noise is present)."
        ),
        "images": {
            "clean": _uri(clean),
            "degraded": _uri(degraded),
            "restored": _uri(restored),
        },
        "timing": {"total_seconds": round(time.perf_counter() - t0, 4)},
    }
