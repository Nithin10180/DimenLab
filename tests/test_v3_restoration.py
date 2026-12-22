"""Comprehensive tests for DimenLab v3.0.0 Image Restoration Studio & Universal Downloads."""
from __future__ import annotations

import base64
import io
import json
import re
import threading
import zipfile

import numpy as np
import pytest
from PIL import Image

from config import Config
from tests.conftest import make_app
from utils.limits import BusyError


def _png_bytes(arr: np.ndarray, mode: str | None = None, exif: bytes | None = None) -> bytes:
    buf = io.BytesIO()
    im = Image.fromarray(arr, mode=mode)
    kwargs = {"exif": exif} if exif else {}
    im.save(buf, format="PNG", **kwargs)
    return buf.getvalue()


def _jpeg_bytes(arr: np.ndarray, exif: bytes | None = None, quality: int = 92) -> bytes:
    buf = io.BytesIO()
    im = Image.fromarray(arr)
    kwargs = {"quality": quality}
    if exif:
        kwargs["exif"] = exif
    im.save(buf, format="JPEG", **kwargs)
    return buf.getvalue()


def _textured_rgb(h: int = 96, w: int = 128) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w]
    checker = (((yy // 8) + (xx // 8)) % 2).astype(np.float32)
    r = np.clip(40 + 180 * checker + 20 * np.sin(xx / 5.0), 0, 255)
    g = np.clip(60 + 140 * (xx / max(w - 1, 1)) + 30 * checker, 0, 255)
    b = np.clip(180 - 110 * (yy / max(h - 1, 1)), 0, 255)
    return np.stack([r, g, b], axis=2).astype(np.uint8)


def _decode_data_uri(uri: str) -> bytes:
    assert uri.startswith("data:") and ";base64," in uri
    return base64.b64decode(uri.split(",", 1)[1])


# ------------------------------------------------------------------ pages & CSP
V3_PAGES = ["/image-restoration", "/image-enhancement", "/image-upscaling", "/image-utilities", "/experiments"]


@pytest.mark.parametrize("path", V3_PAGES)
def test_v3_pages_render_csp_clean(client, path):
    r = client.get(path)
    assert r.status_code == 200
    html = r.get_data(as_text=True)
    assert "DimenLab" in html
    assert '<script type="module" src="/static/js/app.js"></script>' in html
    assert not re.search(r"<script(?![^>]*\bsrc=)[^>]*>\s*\S", html), f"inline script on {path}"
    assert not re.search(r"\son[a-z]+\s*=\s*[\"']", html), f"inline handler on {path}"


def test_homepage_and_about_keep_restoration_and_dataset_copy(client):
    home = client.get("/").get_data(as_text=True)
    about = client.get("/about").get_data(as_text=True)
    assert "seven other built-in datasets" in home
    assert "Image Restoration Studio" in home
    assert "Seven more built-in datasets" in about
    assert "Image Restoration Studio" in about


def test_grouped_collapsible_sidebar_rendered(client):
    html = client.get("/image-restoration").get_data(as_text=True)
    for label in ("Machine Learning Labs", "Image Studio", "Experiments", "Learn"):
        assert label in html
    assert "<details class=\"nav-group\"" in html


# ------------------------------------------------------------------ capabilities & version
def test_health_version_and_capabilities(client):
    h = client.get("/api/health").get_json()["data"]
    assert h["version"] == "3.0.0"

    caps = client.get("/api/restore/capabilities").get_json()["data"]
    assert caps["conventional_methods"]["deblur"] == ["wiener", "richardson_lucy", "unsharp", "edge_sharpen"]
    assert isinstance(caps["neural_super_resolution"]["available"], bool)
    assert caps["limits"]["max_restore_dimension"] > 0
    assert caps["limits"]["max_output_pixels"] > 0
    assert caps["limits"]["max_batch_images"] > 0


# ------------------------------------------------------------------ synthetic degradation demo (full-reference!)
def test_synthetic_gaussian_wiener_improves_psnr(client):
    r = client.post("/api/restore/demo", json={
        "sample_id": "architecture",
        "blur_type": "gaussian",
        "blur_radius": 1.6,
        "noise_sigma": 0.005,
        "restore_method": "wiener",
        "regularization": 0.01,
    })
    assert r.status_code == 200
    d = r.get_json()["data"]
    assert d["improved"] is True
    assert d["metrics_restored_vs_clean"]["mse"] < d["metrics_degraded_vs_clean"]["mse"]
    assert d["deltas"]["psnr_delta_db"] > 0
    for key in ("clean", "degraded", "restored"):
        raw = _decode_data_uri(d["images"][key])
        im = Image.open(io.BytesIO(raw))
        assert im.size == (d["sample"]["width"], d["sample"]["height"])


def test_synthetic_motion_wiener_and_rl_restore(client):
    for method in ("wiener", "richardson_lucy"):
        r = client.post("/api/restore/demo", json={
            "sample_id": "grayscale_target",
            "blur_type": "motion",
            "motion_length": 9,
            "motion_angle": 0,
            "noise_sigma": 0.0,
            "restore_method": method,
            "regularization": 0.02,
            "iterations": 8,
        })
        assert r.status_code == 200
        d = r.get_json()["data"]
        assert d["improved"] is True, f"{method} failed to improve synthetic motion blur"
        assert d["metrics_restored_vs_clean"]["mse"] < d["metrics_degraded_vs_clean"]["mse"]
        assert d["deltas"]["psnr_delta_db"] > 0


# ------------------------------------------------------------------ deblur, denoise, sharpen, auto enhance
@pytest.mark.parametrize("method", ["wiener", "richardson_lucy", "unsharp", "edge_sharpen"])
def test_deblur_methods_preserve_dims_and_withhold_fake_fr_metrics(client, method):
    raw = _png_bytes(_textured_rgb(80, 100))
    params = {"pipeline": [{"op": "deblur", "method": method, "blur_type": "gaussian", "blur_radius": 1.2, "iterations": 4}], "output_format": "png"}
    r = client.post("/api/restore/apply", data={"params": json.dumps(params), "file": (io.BytesIO(raw), "test.png")}, content_type="multipart/form-data")
    assert r.status_code == 200
    d = r.get_json()["data"]
    assert d["dimensions"]["output"]["width"] == 100
    assert d["dimensions"]["output"]["height"] == 80
    assert d["full_reference_metrics"] is None
    assert "NOT reported" in d["metric_caveat"]
    assert d["filename"].startswith("DimenLab_Deblur_")
    decoded = _decode_data_uri(d["images"]["download_data_uri"])
    assert len(decoded) == d["output_bytes"]
    with Image.open(io.BytesIO(decoded)) as im:
        assert im.size == (100, 80)


def test_auto_enhance_skips_sharpening_on_already_sharp_and_constant_images(client):
    # Constant gray image -> should NOT blow up or fail
    const_raw = _png_bytes(np.full((64, 64, 3), 128, dtype=np.uint8))
    r1 = client.post("/api/restore/auto", data={"params": json.dumps({"output_format": "png"}), "file": (io.BytesIO(const_raw), "const.png")}, content_type="multipart/form-data")
    assert r1.status_code == 200
    d1 = r1.get_json()["data"]
    assert d1["dimensions"]["output"]["width"] == 64
    assert not any("sharpen" in s.lower() or "deblur" in s.lower() for s in d1["auto_enhancement"]["applied"])

    # High-contrast sharp checkerboard -> already sharp, should skip sharpening
    sharp_raw = _png_bytes(_textured_rgb(96, 96))
    r2 = client.post("/api/restore/auto", data={"params": json.dumps({"output_format": "png"}), "file": (io.BytesIO(sharp_raw), "sharp.png")}, content_type="multipart/form-data")
    assert r2.status_code == 200
    d2 = r2.get_json()["data"]
    assert not any("sharpen" in s.lower() for s in d2["auto_enhancement"]["applied"])


@pytest.mark.parametrize("method", ["gaussian", "median", "bilateral", "nlm"])
def test_denoise_reduces_estimated_noise(client, method):
    rng = np.random.default_rng(7)
    clean = np.full((64, 64, 3), 120, dtype=np.float32)
    noisy = np.clip(clean + rng.normal(0, 22, clean.shape), 0, 255).astype(np.uint8)
    params = {"pipeline": [{"op": "denoise", "method": method, "preset": "medium"}], "output_format": "png"}
    r = client.post("/api/restore/apply", data={"params": json.dumps(params), "file": (io.BytesIO(_png_bytes(noisy)), "noisy.png")}, content_type="multipart/form-data")
    assert r.status_code == 200
    d = r.get_json()["data"]
    assert d["metrics_after"]["estimated_noise"] < d["metrics_before"]["estimated_noise"]


# ------------------------------------------------------------------ upscaling
@pytest.mark.parametrize("scale,expected", [("1.5", (150, 120)), ("2", (200, 160)), ("3", (300, 240)), ("4", (400, 320))])
def test_upscale_scales_and_interpolation_caveat(client, scale, expected):
    raw = _png_bytes(_textured_rgb(80, 100))
    params = {"pipeline": [{"op": "upscale", "scale": scale, "method": "lanczos", "sharpen": 0.2}], "output_format": "png"}
    r = client.post("/api/restore/apply", data={"params": json.dumps(params), "file": (io.BytesIO(raw), "small.png")}, content_type="multipart/form-data")
    assert r.status_code == 200
    d = r.get_json()["data"]
    assert (d["dimensions"]["output"]["width"], d["dimensions"]["output"]["height"]) == expected
    assert d["images"]["diff_heatmap"] is None  # dims differ -> never fake diff heatmap
    assert any("does not recover" in n.lower() for n in d["notes"])


def test_upscale_rejects_excessive_output_pixels():
    app = make_app(max_output_pixels=50_000)
    cl = app.test_client()
    raw = _png_bytes(_textured_rgb(160, 160))
    params = {"pipeline": [{"op": "upscale", "scale": "4", "method": "bicubic"}], "output_format": "png"}
    r = cl.post("/api/restore/apply", data={"params": json.dumps(params), "file": (io.BytesIO(raw), "big.png")}, content_type="multipart/form-data")
    assert r.status_code == 413


# ------------------------------------------------------------------ color, old photo & document
def test_color_enhancement_pipeline(client):
    dark = (_textured_rgb(64, 64) * 0.35).astype(np.uint8)
    params = {"pipeline": [{"op": "color", "exposure": 0.8, "brightness": 0.05, "contrast": 1.1, "gamma": 1.2, "shadows": 0.2, "highlights": -0.1, "clahe": 0.4, "white_balance": 0.5, "saturation": 1.1}], "output_format": "png"}
    r = client.post("/api/restore/apply", data={"params": json.dumps(params), "file": (io.BytesIO(_png_bytes(dark)), "dark.png")}, content_type="multipart/form-data")
    assert r.status_code == 200
    d = r.get_json()["data"]
    assert d["metrics_after"]["brightness"] > d["metrics_before"]["brightness"]


def test_old_photo_and_document_with_perspective_and_adaptive_threshold(client):
    raw = _png_bytes(_textured_rgb(80, 100))
    r1 = client.post("/api/restore/apply", data={
        "params": json.dumps({"pipeline": [{"op": "old_photo", "denoise_strength": 0.3}], "output_format": "png"}),
        "file": (io.BytesIO(raw), "old.png"),
    }, content_type="multipart/form-data")
    assert r1.status_code == 200

    r2 = client.post("/api/restore/apply", data={
        "params": json.dumps({"pipeline": [{"op": "document", "bg_cleanup": True, "adaptive_threshold": True, "corners": [[0.05, 0.05], [0.95, 0.08], [0.92, 0.95], [0.04, 0.92]]}], "output_format": "png"}),
        "file": (io.BytesIO(raw), "doc.png"),
    }, content_type="multipart/form-data")
    assert r2.status_code == 200
    d2 = r2.get_json()["data"]
    assert d2["dimensions"]["output"]["mode"] == "L"
    assert any("never invents" in n.lower() for n in d2["notes"])


# ------------------------------------------------------------------ image modes, EXIF, resize warning & security
def test_grayscale_transparent_png_to_jpeg_and_exif_rotation(client):
    # Grayscale
    gray = _png_bytes(np.full((48, 64), 110, dtype=np.uint8), mode="L")
    rg = client.post("/api/restore/apply", data={"params": json.dumps({"pipeline": [{"op": "color", "contrast": 1.1}], "output_format": "png"}), "file": (io.BytesIO(gray), "g.png")}, content_type="multipart/form-data")
    assert rg.status_code == 200
    assert rg.get_json()["data"]["dimensions"]["output"]["mode"] == "L"

    # Transparent RGBA -> PNG preserves alpha, JPEG flattens cleanly
    rgba = np.zeros((48, 48, 4), dtype=np.uint8)
    rgba[:, :, 0] = 220
    rgba[:, :, 3] = 128
    rgba_raw = _png_bytes(rgba, mode="RGBA")
    rp = client.post("/api/restore/apply", data={"params": json.dumps({"pipeline": [], "output_format": "png"}), "file": (io.BytesIO(rgba_raw), "a.png")}, content_type="multipart/form-data")
    assert rp.status_code == 200
    with Image.open(io.BytesIO(_decode_data_uri(rp.get_json()["data"]["images"]["download_data_uri"]))) as im:
        assert im.mode == "RGBA"

    rj = client.post("/api/restore/apply", data={"params": json.dumps({"pipeline": [], "output_format": "jpeg", "quality": 85}), "file": (io.BytesIO(rgba_raw), "a.png")}, content_type="multipart/form-data")
    assert rj.status_code == 200
    with Image.open(io.BytesIO(_decode_data_uri(rj.get_json()["data"]["images"]["download_data_uri"]))) as im:
        assert im.mode == "RGB"

    # EXIF orientation=6 (90 CW) on 80x40 image -> rotated to 40x80
    ex = Image.Exif()
    ex[274] = 6
    rot_raw = _jpeg_bytes(np.zeros((40, 80, 3), dtype=np.uint8), exif=ex.tobytes())
    rr = client.post("/api/restore/apply", data={"params": json.dumps({"pipeline": [], "output_format": "png"}), "file": (io.BytesIO(rot_raw), "r.jpg")}, content_type="multipart/form-data")
    assert rr.status_code == 200
    dims = rr.get_json()["data"]["dimensions"]["output"]
    assert (dims["width"], dims["height"]) == (40, 80)


def test_resize_warning_when_exceeding_max_restore_dimension():
    app = make_app(max_restore_dimension=64)
    cl = app.test_client()
    raw = _png_bytes(_textured_rgb(90, 120))
    r = cl.post("/api/restore/apply", data={"params": json.dumps({"pipeline": [], "output_format": "png"}), "file": (io.BytesIO(raw), "large.png")}, content_type="multipart/form-data")
    assert r.status_code == 200
    body = r.get_json()
    assert body["data"]["dimensions"]["was_resized_for_limit"] is True
    assert max(body["data"]["dimensions"]["output"]["width"], body["data"]["dimensions"]["output"]["height"]) == 64
    assert any("resized" in w.lower() for w in body["warnings"])


def test_invalid_image_and_oversized_upload_rejected(client):
    r_bad = client.post("/api/restore/apply", data={"params": "{}", "file": (io.BytesIO(b"not an image at all"), "fake.png")}, content_type="multipart/form-data")
    assert r_bad.status_code in (400, 415, 422)

    app_small = make_app(max_image_upload_bytes=1024)
    cl_small = app_small.test_client()
    r_big = cl_small.post("/api/restore/apply", data={"params": "{}", "file": (io.BytesIO(b"0" * 5000), "big.png")}, content_type="multipart/form-data")
    assert r_big.status_code == 413


# ------------------------------------------------------------------ zero disk spool & concurrency
def test_large_upload_never_spools_to_disk(client, monkeypatch):
    # >500 KB (Werkzeug default spool threshold) must stay strictly in BytesIO!
    big_arr = np.random.default_rng(1).integers(0, 256, (500, 500, 3), dtype=np.uint8)
    raw = _png_bytes(big_arr)
    assert len(raw) > 550_000

    import tempfile
    called = []
    orig_spooldir = tempfile.SpooledTemporaryFile
    orig_tmp = tempfile.TemporaryFile
    monkeypatch.setattr(tempfile, "SpooledTemporaryFile", lambda *a, **kw: called.append("spool") or orig_spooldir(*a, **kw))
    monkeypatch.setattr(tempfile, "TemporaryFile", lambda *a, **kw: called.append("tmp") or orig_tmp(*a, **kw))

    r = client.post("/api/restore/analyze", data={"params": "{}", "file": (io.BytesIO(raw), "noise.png")}, content_type="multipart/form-data")
    assert r.status_code == 200
    assert called == [], f"Unexpected temp-file creation: {called}"


def test_concurrent_request_returns_503_busy(app, client):
    slot = app.extensions["dimenlab"].slot
    with slot.acquire():
        r = client.post("/api/restore/demo", json={"sample_id": "cat", "blur_type": "gaussian", "restore_method": "wiener"})
        assert r.status_code == 503
        assert r.get_json()["error"]["code"] == "busy"
        assert r.headers.get("Retry-After")


# ------------------------------------------------------------------ server ZIP export integrity
def test_export_zip_endpoint_valid_and_safe(client):
    png_b64 = base64.b64encode(_png_bytes(np.zeros((8, 8, 3), dtype=np.uint8))).decode("ascii")
    r = client.post("/api/export/zip", json={
        "archive_name": "Test_Bundle",
        "files": [
            {"filename": "../evil.png", "data_uri": f"data:image/png;base64,{png_b64}"},
            {"filename": "metrics.json", "text": '{"ok": true}'},
            {"filename": "metrics.json", "text": '{"dup": 2}'},
        ],
    })
    assert r.status_code == 200
    assert r.mimetype == "application/zip"
    assert r.headers["Cache-Control"] == "no-store"
    with zipfile.ZipFile(io.BytesIO(r.data)) as zf:
        names = zf.namelist()
        assert len(names) == 3
        assert all(".." not in n and "/" not in n for n in names)
        assert zf.testzip() is None

    r_bad = client.post("/api/export/zip", json={"files": [{"filename": "bad.html", "data_uri": "data:text/javascript;base64,YWxlcnQoMSk="}]})
    assert r_bad.status_code in (400, 422)


# ------------------------------------------------------------------ Restore Clarity & Auto Enhance WB fix
@pytest.mark.parametrize("mode", ["natural", "balanced", "strong"])
def test_restore_clarity_preserves_dims_colors_and_bokeh(client, mode):
    from scipy.ndimage import gaussian_filter

    # Synthesize a warm golden bokeh background + sharp high-contrast subject patch blurred by Gaussian sigma=2.0
    bg = np.zeros((96, 128, 3), dtype=np.float32)
    bg[:, :, 0], bg[:, :, 1], bg[:, :, 2] = 0.85, 0.72, 0.25
    bg[28:68, 44:84] = [0.05, 0.55, 0.75]  # turquoise bird-like patch
    bg[40:56, 56:72] = [0.08, 0.08, 0.10]  # dark eye/beak-like patch
    blurred = np.stack([gaussian_filter(bg[:, :, c], sigma=2.0) for c in range(3)], axis=2)
    raw = _png_bytes(np.clip(blurred * 255, 0, 255).astype(np.uint8))

    r = client.post("/api/restore/clarity", data={"params": json.dumps({"mode": mode, "output_format": "png"}), "file": (io.BytesIO(raw), "bird.png")}, content_type="multipart/form-data")
    assert r.status_code == 200
    d = r.get_json()["data"]
    assert d["dimensions"]["output"]["width"] == 128 and d["dimensions"]["output"]["height"] == 96
    assert d["full_reference_metrics"] is None
    assert d["filename"].startswith(f"DimenLab_Clarity_{mode}_")

    out_arr = np.asarray(Image.open(io.BytesIO(_decode_data_uri(d["images"]["download_data_uri"]))).convert("RGB"), dtype=np.float32) / 255.0
    # Warm golden corner bokeh MUST stay warm golden (no pink chroma clip, no gray-world WB shift!)
    corner_diff = float(np.mean(np.abs(out_arr[:12, :12] - blurred[:12, :12])))
    assert corner_diff < 0.015, f"Bokeh color shifted unexpectedly: {corner_diff}"


def test_restore_clarity_ai_unavailable_returns_501(client, monkeypatch):
    from services import ai_restoration
    monkeypatch.setattr(ai_restoration, "ai_status", lambda: {"onnxruntime_installed": False, "available": False, "upscale_4x_available": False, "models": {}, "setup_hint": "Install requirements-ai.txt"})
    raw = _png_bytes(_textured_rgb(64, 64))
    r = client.post("/api/restore/clarity", data={"params": json.dumps({"mode": "ai", "output_format": "png"}), "file": (io.BytesIO(raw), "t.png")}, content_type="multipart/form-data")
    assert r.status_code == 501
    assert r.get_json()["error"]["code"] == "ai_model_unavailable"


def test_auto_enhance_skips_white_balance_on_rich_warm_bokeh(client):
    bg = np.zeros((80, 100, 3), dtype=np.uint8)
    bg[:, :, 0], bg[:, :, 1], bg[:, :, 2] = 210, 185, 70  # golden bokeh
    bg[25:55, 35:65] = [20, 140, 190]
    r = client.post("/api/restore/auto", data={"params": json.dumps({"output_format": "png"}), "file": (io.BytesIO(_png_bytes(bg)), "bokeh.png")}, content_type="multipart/form-data")
    assert r.status_code == 200
    ae = r.get_json()["data"]["auto_enhancement"]
    assert not any("white balance" in s.lower() for s in ae["applied"])
    assert any("white balance skipped" in s.lower() for s in ae["skipped"])


def test_estimate_blur_sigma_higher_for_blurred_than_sharp():
    from scipy.ndimage import gaussian_filter
    from services.image_restoration import estimate_blur_sigma

    sharp = (_textured_rgb(96, 96).mean(axis=2) / 255.0).astype(np.float32)
    blur = gaussian_filter(sharp, sigma=2.2).astype(np.float32)
    assert estimate_blur_sigma(blur)["estimated_sigma"] > estimate_blur_sigma(sharp)["estimated_sigma"]
