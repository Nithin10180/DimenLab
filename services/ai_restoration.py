"""Optional local ONNX CPU image restoration & super-resolution backend.

Never imported or required in the lightweight Render deployment:
* ``requirements.txt`` does NOT include ``onnxruntime``, ``torch``, or ``cv2``.
* Enable locally by running ``pip install -r requirements-ai.txt`` and placing
  validated ONNX weights in ``dimenlab/models/`` (or ``DIMENLAB_AI_MODELS_DIR``):
    - ``deblurring_nafnet_2025may.onnx`` (OpenCV Zoo NAFNet, MIT License)
    - ``realesr-general-x4v3.onnx``      (Real-ESRGAN general-x4v3, BSD-3-Clause)
"""
from __future__ import annotations

import importlib.util
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from utils.errors import OptionalDependencyError

ROOT = Path(__file__).resolve().parents[1]
NAFNET_FILENAME = "deblurring_nafnet_2025may.onnx"
ESRGAN_FILENAME = "realesr-general-x4v3.onnx"


def models_dir() -> Path:
    env_dir = os.environ.get("DIMENLAB_AI_MODELS_DIR")
    return Path(env_dir) if env_dir else (ROOT / "models")


def _has_ort() -> bool:
    return importlib.util.find_spec("onnxruntime") is not None


def ai_status() -> dict[str, Any]:
    """Inspect optional ONNX Runtime + local model files without loading heavy libs."""
    mdir = models_dir()
    has_ort = _has_ort()
    naf_path = mdir / NAFNET_FILENAME
    esr_path = mdir / ESRGAN_FILENAME
    naf_ok = bool(has_ort and naf_path.is_file())
    esr_ok = bool(has_ort and esr_path.is_file())
    return {
        "onnxruntime_installed": has_ort,
        "available": naf_ok,
        "upscale_4x_available": esr_ok,
        "models": {
            "nafnet_deblur": {
                "filename": NAFNET_FILENAME,
                "present": naf_path.is_file(),
                "ready": naf_ok,
                "license": "MIT",
                "source": "https://huggingface.co/opencv/deblurring_nafnet",
            },
            "realesrgan_x4v3": {
                "filename": ESRGAN_FILENAME,
                "present": esr_path.is_file(),
                "ready": esr_ok,
                "license": "BSD-3-Clause",
                "source": "https://huggingface.co/Heliosoph/realesrgan-onnx",
            },
        },
        "setup_hint": (
            "Optional AI restoration is disabled on this lightweight build. "
            "To enable locally: pip install -r requirements-ai.txt and place "
            f"{NAFNET_FILENAME} (MIT) in {mdir}."
            if not naf_ok
            else "Local ONNX CPU AI restoration (NAFNet, MIT) is ready."
        ),
    }


@lru_cache(maxsize=2)
def _load_session(path_str: str, threads: int = 4):
    import onnxruntime as ort  # noqa: PLC0415

    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    opts.intra_op_num_threads = max(1, int(threads))
    return ort.InferenceSession(path_str, sess_options=opts, providers=["CPUExecutionProvider"])


def run_nafnet_deblur(arr01: np.ndarray, *, cpu_threads: int = 2) -> np.ndarray:
    """Run full-frame OpenCV Zoo NAFNet ONNX deblurring (reflect-padded to multiple of 32)."""
    status = ai_status()
    if not status["available"]:
        raise OptionalDependencyError(status["setup_hint"], code="ai_model_unavailable")
    model_path = models_dir() / NAFNET_FILENAME
    sess = _load_session(str(model_path), threads=max(1, min(4, cpu_threads)))
    in_name = sess.get_inputs()[0].name

    is_gray = arr01.ndim == 2
    rgb = np.stack([arr01, arr01, arr01], axis=2) if is_gray else arr01
    h, w = rgb.shape[:2]
    pad_h = (32 - h % 32) % 32
    pad_w = (32 - w % 32) % 32
    if pad_h or pad_w:
        inp_hwc = np.pad(rgb, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
    else:
        inp_hwc = rgb
    inp = inp_hwc.transpose(2, 0, 1)[None, ...].astype(np.float32)
    out = sess.run(None, {in_name: inp})[0][0].transpose(1, 2, 0)
    out = np.clip(out[:h, :w], 0.0, 1.0).astype(np.float32)
    if is_gray:
        return (0.299 * out[:, :, 0] + 0.587 * out[:, :, 1] + 0.114 * out[:, :, 2]).astype(np.float32)
    return out


def run_realesrgan_4x(arr01: np.ndarray, *, tile: int = 256, pad: int = 16, cpu_threads: int = 2) -> np.ndarray:
    """Run tiled Real-ESRGAN general-x4v3 ONNX super-resolution (4x spatial)."""
    status = ai_status()
    if not status["upscale_4x_available"]:
        raise OptionalDependencyError(
            f"Optional Real-ESRGAN 4x ONNX model ({ESRGAN_FILENAME}) or onnxruntime is not installed.",
            code="ai_model_unavailable",
        )
    model_path = models_dir() / ESRGAN_FILENAME
    sess = _load_session(str(model_path), threads=max(1, min(4, cpu_threads)))
    in_name = sess.get_inputs()[0].name

    is_gray = arr01.ndim == 2
    rgb = np.stack([arr01, arr01, arr01], axis=2) if is_gray else arr01
    h, w = rgb.shape[:2]
    acc = np.zeros((h * 4, w * 4, 3), dtype=np.float32)
    for y0 in range(0, h, tile):
        for x0 in range(0, w, tile):
            y1, x1 = min(h, y0 + tile), min(w, x0 + tile)
            py0, py1 = max(0, y0 - pad), min(h, y1 + pad)
            px0, px1 = max(0, x0 - pad), min(w, x1 + pad)
            inp = rgb[py0:py1, px0:px1].transpose(2, 0, 1)[None, ...].astype(np.float32)
            pred = np.clip(sess.run(None, {in_name: inp})[0][0].transpose(1, 2, 0), 0.0, 1.0)
            cy0, cx0 = (y0 - py0) * 4, (x0 - px0) * 4
            acc[y0 * 4 : y1 * 4, x0 * 4 : x1 * 4] = pred[cy0 : cy0 + (y1 - y0) * 4, cx0 : cx0 + (x1 - x0) * 4]
    if is_gray:
        return (0.299 * acc[:, :, 0] + 0.587 * acc[:, :, 1] + 0.114 * acc[:, :, 2]).astype(np.float32)
    return acc
