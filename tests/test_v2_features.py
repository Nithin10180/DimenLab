"""Comprehensive automated tests for DimenLab v2.0.0 features and privacy invariants."""
from __future__ import annotations

import base64
import io
import json
import math
import tempfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from services import image_compression as ic
from services import image_studio_ext as ext
from services.interpretation import interpret_comparison, interpret_image_compression, interpret_pca, interpret_target_size, interpret_tsne
from tests.conftest import make_app


def _rgb_photo(h: int = 120, w: int = 160, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    r = np.clip(180 * (xx / max(1, w - 1)) + 45 * np.sin(yy / 5.0) + rng.normal(0, 14, (h, w)), 0, 255)
    g = np.clip(170 * (yy / max(1, h - 1)) + 45 * np.cos(xx / 6.0) + rng.normal(0, 14, (h, w)), 0, 255)
    b = np.clip(110 + 70 * np.sin((xx + yy) / 8.0) + rng.normal(0, 14, (h, w)), 0, 255)
    return np.stack([r, g, b], axis=2).round().astype(np.uint8)


def _encode(arr: np.ndarray, fmt: str = "PNG", **kwargs) -> bytes:
    buf = io.BytesIO()
    mode = "L" if arr.ndim == 2 else "RGBA" if arr.shape[2] == 4 else "RGB"
    Image.fromarray(arr.astype(np.uint8), mode=mode).save(buf, format=fmt, **kwargs)
    return buf.getvalue()


def _post(client, path: str, raw: bytes, filename: str = "img.png", **fields):
    data = {"file": (io.BytesIO(raw), filename), **{k: str(v) for k, v in fields.items()}}
    return client.post(path, data=data, content_type="multipart/form-data")


# ------------------------------------------------------------------ 1. Automatic Rank Advisor
@pytest.mark.parametrize("mode, default_pct", [
    ("max_compression", 85.0),
    ("balanced", 95.0),
    ("max_quality", 99.0),
])
def test_auto_rank_modes_meet_energy_target(client, mode, default_pct):
    raw = _encode(_rgb_photo(80, 100), "PNG")
    r = _post(client, "/api/images/compress", raw, method="svd", mode=mode)
    assert r.status_code == 200, r.get_json()
    d = r.get_json()["data"]
    rec = d["recommendation"]
    assert rec["mode"] == mode
    assert rec["target_energy_pct"] == default_pct
    assert rec["selected_rank"] == rec["recommended_rank"] == d["rank"]["selected"]
    assert d["metrics"]["retained_energy"] >= (default_pct / 100.0) - 1e-9
    # Verify k-1 is strictly below target if k > 1
    if rec["recommended_rank"] > 1:
        r_prev = _post(client, "/api/images/compress", raw, method="svd", mode="manual", rank=rec["recommended_rank"] - 1)
        assert r_prev.get_json()["data"]["metrics"]["retained_energy"] < (default_pct / 100.0) - 1e-9


@pytest.mark.parametrize("target", [80, 85, 90, 95, 97, 99, 99.5])
def test_all_energy_targets_accepted(client, target):
    raw = _encode(_rgb_photo(64, 64), "PNG")
    r = _post(client, "/api/images/compress", raw, method="svd", mode="balanced", target_energy=target)
    assert r.status_code == 200, r.get_json()
    assert r.get_json()["data"]["metrics"]["retained_energy"] >= (target / 100.0) - 1e-9


def test_auto_rank_invalid_target_rejected(client):
    raw = _encode(_rgb_photo(48, 48), "PNG")
    r = _post(client, "/api/images/compress", raw, method="svd", mode="balanced", target_energy=92.3)
    assert r.status_code == 422 and r.get_json()["error"]["field"] == "target_energy"


def test_auto_rank_zero_and_constant_matrices(client):
    for val in (0, 128, 255):
        raw = _encode(np.full((40, 40), val, dtype=np.uint8), "PNG")
        r = _post(client, "/api/images/compress", raw, method="svd", mode="max_quality", target_energy=99.5)
        assert r.status_code == 200
        d = r.get_json()["data"]
        assert d["recommendation"]["recommended_rank"] == 1
        assert d["metrics"]["psnr_infinite"] is True


# ------------------------------------------------------------------ 2. Target File Size
@pytest.mark.parametrize("fmt", ["jpeg", "webp"])
def test_target_file_size_jpeg_and_webp(client, fmt):
    raw = _encode(_rgb_photo(280, 360, seed=9), "PNG")
    target = 15 * 1024
    r = _post(client, "/api/images/target-size", raw, filename="photo.png", target_bytes=target, output_format=fmt, allow_resize="false")
    assert r.status_code == 200, r.get_json()
    d = r.get_json()["data"]
    assert d["output_format"] == fmt
    assert d["target_bytes"] == target
    assert d["output_bytes"] <= target or d["target_achieved"] is False
    if d["target_achieved"]:
        blob = base64.b64decode(d["download_data_uri"].split(",", 1)[1])
        assert len(blob) == d["output_bytes"] <= target
        im_out = Image.open(io.BytesIO(blob))
        assert im_out.size == (360, 280)
    assert d["interpretation"]["headline"]


def test_target_file_size_unmet_and_consent_resize(client):
    noisy = np.random.default_rng(1).integers(0, 256, (600, 800, 3), dtype=np.uint8)
    raw = _encode(noisy, "PNG")
    # 5 KB at full 800x600 noisy JPEG is impossible without downscaling
    r_strict = _post(client, "/api/images/target-size", raw, target_bytes=5120, output_format="jpeg", allow_resize="false")
    assert r_strict.status_code == 200
    d_strict = r_strict.get_json()["data"]
    assert d_strict["target_achieved"] is False
    assert d_strict["was_resized"] is False
    assert any("could not be met" in w.lower() for w in r_strict.get_json()["warnings"])

    # With explicit consent to resize, output downscales proportionally and hits target!
    r_resize = _post(client, "/api/images/target-size", raw, target_bytes=5120, output_format="jpeg", allow_resize="true")
    assert r_resize.status_code == 200
    d_res = r_resize.get_json()["data"]
    assert d_res["target_achieved"] is True
    assert d_res["was_resized"] is True
    assert d_res["output_bytes"] <= 5120
    # Aspect ratio roughly preserved (4:3)
    ratio_orig = 800 / 600
    ratio_out = d_res["output_dimensions"]["width"] / d_res["output_dimensions"]["height"]
    assert ratio_out == pytest.approx(ratio_orig, abs=0.06)


def test_target_file_size_invalid_targets_rejected(client):
    raw = _encode(_rgb_photo(48, 48), "PNG")
    assert _post(client, "/api/images/target-size", raw, target_bytes=500, output_format="jpeg").status_code == 422
    assert _post(client, "/api/images/target-size", raw, target_bytes=20000, output_format="bmp").status_code == 422


# ------------------------------------------------------------------ 3. Multi-Rank Gallery (single SVD)
def test_multi_rank_gallery_monotonic_mse_and_single_svd(client, monkeypatch):
    calls = {"n": 0}
    orig_decompose = ic.decompose_svd

    def counted(arr):
        calls["n"] += 1
        return orig_decompose(arr)

    monkeypatch.setattr(ic, "decompose_svd", counted)
    raw = _encode(_rgb_photo(90, 120), "PNG")
    r = _post(client, "/api/images/compare-ranks", raw)
    assert r.status_code == 200, r.get_json()
    assert calls["n"] == 1, "Multi-rank comparison must run SVD only ONCE"
    d = r.get_json()["data"]
    items = d["items"]
    assert items[-1]["rank"] == 90 and items[-1]["is_full_rank"] is True
    assert all(it["rank"] <= 90 for it in items)
    # Monotonic non-increasing MSE and non-decreasing energy
    for a, b in zip(items, items[1:]):
        assert b["mse"] <= a["mse"] + 1e-12
        assert b["retained_energy"] >= a["retained_energy"] - 1e-12
    assert d["charts"]["ranks"] == [it["rank"] for it in items]


# ------------------------------------------------------------------ 4. PCA vs SVD (28x28)
def test_pca_vs_svd_28x28_fair_comparison(client, requires_fashion):
    raw = _encode(_rgb_photo(100, 120), "JPEG", quality=90)
    r = _post(client, "/api/images/compare-pca-svd", raw, filename="pic.jpg", k_pca=57, r_svd=1)
    assert r.status_code == 200, r.get_json()
    d = r.get_json()["data"]
    assert d["dimensions"]["shared_grid"]["pixels"] == 784
    assert d["pca"]["latent_scalars"] == 57
    assert d["svd"]["factor_scalars"] == 57  # 1 * (28+28+1)
    assert d["pca"]["shared_model_full_scalars"] == 201 * 784
    assert d["svd"]["model_overhead_bytes"] == 0
    assert len(d["matched_budget"]) >= 6
    assert any("not a general-purpose" in w.lower() for w in r.get_json()["warnings"])


# ------------------------------------------------------------------ 5. Image Utilities
def test_image_utilities_convert_transparent_resize_and_exif(client):
    # Transparent PNG -> JPEG flattens alpha onto white cleanly
    rgba = np.zeros((60, 80, 4), dtype=np.uint8)
    rgba[:, :, 0] = 220
    rgba[:, :, 3] = 0  # fully transparent -> must become white (255,255,255) in JPEG!
    raw_rgba = _encode(rgba, "PNG")
    r_jpg = _post(client, "/api/images/utility", raw_rgba, filename="clear.png", output_format="jpeg", quality=95)
    assert r_jpg.status_code == 200, r_jpg.get_json()
    d_jpg = r_jpg.get_json()["data"]
    assert d_jpg["alpha_flattened"] is True
    out_jpg = Image.open(io.BytesIO(base64.b64decode(d_jpg["download_data_uri"].split(",", 1)[1])))
    assert out_jpg.mode == "RGB"
    px = np.asarray(out_jpg)
    assert px.mean() > 250  # white background!

    # Resize by percent + grayscale
    raw_rgb = _encode(_rgb_photo(100, 200), "PNG")
    r_pct = _post(client, "/api/images/utility", raw_rgb, output_format="webp", grayscale="true", resize_mode="percent", percent=50)
    assert r_pct.status_code == 200, r_pct.get_json()
    d_pct = r_pct.get_json()["data"]
    assert d_pct["output_dimensions"] == {"width": 100, "height": 50}
    assert d_pct["output_mode"] == "L"

    # Resize by dimensions preserving aspect ratio
    r_dim = _post(client, "/api/images/utility", raw_rgb, output_format="png", resize_mode="dimensions", width=80, maintain_aspect="true")
    assert r_dim.status_code == 200
    assert r_dim.get_json()["data"]["output_dimensions"] == {"width": 80, "height": 40}

    # EXIF orientation tag = 6 (90° CW -> portrait 60x80 rotated from 80x60)
    im = Image.fromarray(_rgb_photo(60, 80))
    ex = im.getexif()
    ex[274] = 6  # Rotate 90 CW
    ex[0x010E] = "secret-gps-note-999"
    buf = io.BytesIO()
    im.save(buf, format="JPEG", exif=ex.tobytes(), quality=90)
    r_ex = _post(client, "/api/images/utility", buf.getvalue(), filename="rot.jpg", output_format="png")
    assert r_ex.status_code == 200
    d_ex = r_ex.get_json()["data"]
    assert d_ex["exif_oriented"] is True
    assert d_ex["output_dimensions"] == {"width": 60, "height": 80}
    out_bytes = base64.b64decode(d_ex["download_data_uri"].split(",", 1)[1])
    assert b"secret-gps-note-999" not in out_bytes


# ------------------------------------------------------------------ 6. Privacy: >500 KB InMemoryRequest zero-disk-spool
def _raw_multipart(boundary: str, fields: list[tuple[str, str]], file_tuple: tuple[str, str, str, bytes]) -> bytes:
    """Build multipart/form-data bytes directly in RAM (bypasses Werkzeug test client's own 500 KB encoder spool)."""
    parts: list[bytes] = []
    b = boundary.encode("ascii")
    for k, v in fields:
        parts.append(b"--" + b + b"\r\n")
        parts.append(f'Content-Disposition: form-data; name="{k}"\r\n\r\n'.encode("utf-8"))
        parts.append(v.encode("utf-8") + b"\r\n")
    field_name, filename, ctype, content = file_tuple
    parts.append(b"--" + b + b"\r\n")
    parts.append(f'Content-Disposition: form-data; name="{field_name}"; filename="{filename}"\r\n'.encode("utf-8"))
    parts.append(f"Content-Type: {ctype}\r\n\r\n".encode("ascii"))
    parts.append(content + b"\r\n")
    parts.append(b"--" + b + b"--\r\n")
    return b"".join(parts)


def test_large_upload_over_500kb_never_spools_to_disk(tmp_path, monkeypatch):
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setenv("TMP", str(tmp_path))
    monkeypatch.setenv("TEMP", str(tmp_path))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))

    # Generate a > 650 KB PNG (exceeds Werkzeug's default 500 KB SpooledTemporaryFile threshold!)
    noisy = np.random.default_rng(123).integers(0, 256, (500, 500, 3), dtype=np.uint8)
    raw = _encode(noisy, "PNG")
    assert len(raw) > 550 * 1024, f"Expected >550 KB PNG, got {len(raw)}"

    app = make_app(max_image_upload_bytes=4 * 1024 * 1024, max_image_dimension=256, max_svd_rank=256)
    seen_streams: list[type] = []

    @app.before_request
    def _record_stream():
        from flask import request
        if request.path in {"/api/images/compress", "/api/reduce/pca"} and "file" in request.files:
            seen_streams.append(type(request.files["file"].stream))

    c = app.test_client()
    boundary = "----DimenLabBoundaryTest123"
    body_img = _raw_multipart(boundary, [("method", "svd"), ("rank", "10")], ("file", "large_noise.png", "image/png", raw))
    before = set(tmp_path.rglob("*"))
    r = c.post("/api/images/compress", data=body_img, content_type=f"multipart/form-data; boundary={boundary}")
    after = set(tmp_path.rglob("*"))
    assert r.status_code == 200, r.get_json()
    assert after == before, f"Upload >500 KB leaked temp files to disk: {after - before}"
    assert seen_streams[-1] is io.BytesIO

    # Verify the same zero-spool guarantee for a >550 KB CSV upload!
    rng = np.random.default_rng(7)
    csv_header = "id,label," + ",".join(f"f{i}" for i in range(60)) + "\n"
    mat = rng.normal(0, 1, (1100, 60))
    lines = [csv_header] + [f"r{j},{j % 3}," + ",".join(f"{v:.6f}" for v in mat[j]) + "\n" for j in range(1100)]
    csv_bytes = "".join(lines).encode("utf-8")
    assert len(csv_bytes) > 550 * 1024
    body_csv = _raw_multipart(
        boundary,
        [("params", json.dumps({"dataset": "custom", "n_components": 5, "sample_size": 100, "target_col": "label", "id_col": "id", "viz_dims": 2}))],
        ("file", "big.csv", "text/csv", csv_bytes),
    )
    before_csv = set(tmp_path.rglob("*"))
    rc = c.post("/api/reduce/pca", data=body_csv, content_type=f"multipart/form-data; boundary={boundary}")
    after_csv = set(tmp_path.rglob("*"))
    assert rc.status_code == 200, rc.get_json()
    assert after_csv == before_csv, f"CSV >500 KB leaked temp files to disk: {after_csv - before_csv}"
    assert seen_streams[-1] is io.BytesIO


# ------------------------------------------------------------------ 7. Report previews, escaping & interpretation
def test_report_accepts_safe_preview_and_rejects_malicious_uri(client):
    raw = _encode(_rgb_photo(40, 40), "PNG")
    res = _post(client, "/api/images/compress", raw, method="svd", rank=8).get_json()["data"]
    assert res["interpretation"]["headline"]
    assert res["interpretation"]["technical_explanation"]

    # Inject malicious URI & XSS string to verify strict allowlist + Jinja autoescaping
    payload = dict(res)
    payload["images"] = {
        "original_display": res["images"]["original_display"],
        "reconstruction": "javascript:alert(1)",
        "error_heatmap": "data:text/html;base64,PHNjcmlwdD5hbGVydCgxKTwvc2NyaXB0Pg==",
    }
    payload["notes"] = ["<script>window.__xss=1</script>"]
    rep = client.post("/api/export/report", data={"payload": json.dumps(payload)})
    assert rep.status_code == 200
    html = rep.get_data(as_text=True)
    assert "data:image/png;base64," in html
    assert "javascript:alert" not in html
    assert "data:text/html;base64" not in html
    assert "<script>window.__xss" not in html
    assert "&lt;script&gt;window.__xss=1&lt;/script&gt;" in html


def test_interpretation_present_on_pca_and_tsne(client):
    rp = client.post("/api/reduce/pca", json={"dataset": "iris", "n_components": 3, "sample_size": 150, "viz_dims": 2})
    assert rp.status_code == 200
    ip = rp.get_json()["data"]["interpretation"]
    assert "PCA" in ip["headline"] and ip["technical_explanation"]

    rt = client.post("/api/reduce/tsne", json={"dataset": "iris", "sample_size": 60, "perplexity": 15, "max_iter": 300})
    assert rt.status_code == 200
    it = rt.get_json()["data"]["interpretation"]
    assert "t-SNE" in it["headline"] and it["points"]


def test_learn_page_includes_v2_pca_and_svd_demos(client):
    r = client.get("/learn")
    assert r.status_code == 200
    html = r.get_data(as_text=True)
    assert "svd-preset" in html and "pj-dataset" in html and "6&times;6 SVD" in html
