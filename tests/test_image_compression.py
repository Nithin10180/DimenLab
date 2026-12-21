"""Tests for the Live Image Compression Studio (security, SVD math, Fashion-MNIST PCA, privacy, exports)."""
from __future__ import annotations

import base64
import io
import json
import math
import struct
import threading
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, PngImagePlugin

from services.image_compression import compute_ssim, decode_and_validate_image
from tests.conftest import make_app


def _make_img_bytes(arr: np.ndarray, fmt: str = "PNG", *, exif: bool = False, text_meta: bool = False) -> bytes:
    buf = io.BytesIO()
    mode = "L" if arr.ndim == 2 else "RGBA" if arr.shape[2] == 4 else "RGB"
    im = Image.fromarray(arr.astype(np.uint8), mode=mode)
    kwargs: dict = {}
    if fmt == "PNG" and text_meta:
        info = PngImagePlugin.PngInfo()
        info.add_text("SecretAuthor", "ultra-secret-exif-marker-4821")
        kwargs["pnginfo"] = info
    if fmt == "JPEG" and exif:
        ex = im.getexif()
        ex[0x010E] = "ultra-secret-exif-marker-4821"  # ImageDescription
        kwargs["exif"] = ex.tobytes()
    if fmt == "JPEG":
        kwargs["quality"] = 92
    im.save(buf, format=fmt, **kwargs)
    return buf.getvalue()


def _synthetic_rgb(h: int = 80, w: int = 120, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    r = np.clip(255.0 * (0.2 + 0.6 * xx / max(1, w - 1) + 0.18 * np.sin(yy / 7.0)), 0, 255)
    g = np.clip(255.0 * (0.15 + 0.7 * yy / max(1, h - 1) + 0.15 * np.cos(xx / 9.0)), 0, 255)
    b = np.clip(rng.normal(128, 25, (h, w)), 0, 255)
    return np.stack([r, g, b], axis=2).round().astype(np.uint8)


def _synthetic_gray(h: int = 64, w: int = 96) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    g = 0.5 + 0.45 * np.sin(xx / 6.0) * np.cos(yy / 8.0)
    return (g * 255.0).round().astype(np.uint8)


def _decode_data_uri_png(uri: str) -> bytes:
    assert uri.startswith("data:image/png;base64,")
    return base64.b64decode(uri.split(",", 1)[1])


def _png_chunk_types(png_bytes: bytes) -> list[bytes]:
    assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n")
    pos = 8
    chunks = []
    while pos < len(png_bytes):
        length = struct.unpack(">I", png_bytes[pos : pos + 4])[0]
        ctype = png_bytes[pos + 4 : pos + 8]
        chunks.append(ctype)
        pos += 12 + length
    return chunks


def _post_img(client, raw: bytes, filename: str = "photo.png", **fields):
    data = {"file": (io.BytesIO(raw), filename), **{k: str(v) for k, v in fields.items()}}
    return client.post("/api/images/compress", data=data, content_type="multipart/form-data")


# ------------------------------------------------------------------ valid uploads
@pytest.mark.parametrize("fmt, ext", [
    ("JPEG", "photo.jpg"),
    ("JPEG", "photo.jpeg"),
    ("JPEG", "PHOTO.JPG"),
    ("JPEG", "photo.jfif"),
    ("JPEG", "photo.jpe"),
    ("MPO", "camera.mpo"),
    ("MPO", "iphone.jpg"),
    ("PNG", "photo.png"),
    ("PNG", "anim.apng"),
    ("WEBP", "photo.webp"),
    ("AVIF", "photo.avif"),
    ("GIF", "photo.gif"),
    ("BMP", "photo.bmp"),
    ("TIFF", "photo.tif"),
    ("TIFF", "photo.tiff"),
    ("PPM", "photo.ppm"),
    ("TGA", "photo.tga"),
    ("PCX", "photo.pcx"),
    ("QOI", "photo.qoi"),
    ("JPEG2000", "photo.jp2"),
    ("DDS", "photo.dds"),
    ("SGI", "photo.sgi"),
])
def test_valid_rgb_formats_and_dimension_preservation(client, fmt, ext):
    Image.init()
    if fmt not in Image.SAVE:
        pytest.skip(f"Pillow build on this platform has no {fmt} encoder")
    arr = _synthetic_rgb(64, 96)
    raw = _make_img_bytes(arr, fmt=fmt)
    r = _post_img(client, raw, filename=ext, method="svd", rank=16)
    assert r.status_code == 200, (fmt, ext, r.get_json())
    d = r.get_json()["data"]
    assert d["dimensions"]["processed"] == {"width": 96, "height": 64, "channels": 3, "mode": "RGB"}
    assert d["dimensions"]["reconstructed"] == {"width": 96, "height": 64, "channels": 3, "mode": "RGB"}
    assert d["dimensions"]["dimensions_preserved"] is True
    # Downloaded PNG matches exact dimensions and contains NO metadata chunks
    png_bytes = _decode_data_uri_png(d["images"]["reconstruction_download_png"])
    assert _png_chunk_types(png_bytes) == [b"IHDR", b"IDAT", b"IEND"]
    im_out = Image.open(io.BytesIO(png_bytes))
    assert im_out.size == (96, 64) and im_out.mode == "RGB"
    assert d["storage"]["reconstructed_png_bytes"] == len(png_bytes)


def test_ico_multiframe_gif_and_scientific_modes(client):
    rgb = Image.fromarray(_synthetic_rgb(48, 48))
    # ICO
    b_ico = io.BytesIO()
    rgb.save(b_ico, format="ICO", sizes=[(16, 16), (32, 32), (48, 48)])
    r_ico = _post_img(client, b_ico.getvalue(), filename="icon.ico", method="svd", rank=8)
    assert r_ico.status_code == 200 and r_ico.get_json()["data"]["dimensions"]["processed"]["width"] == 48

    # Animated GIF (multi-frame + palette)
    pal = rgb.convert("P")
    b_gif = io.BytesIO()
    pal.save(b_gif, format="GIF", save_all=True, append_images=[pal.transpose(Image.FLIP_LEFT_RIGHT)])
    r_gif = _post_img(client, b_gif.getvalue(), filename="loop.gif", method="svd", rank=8)
    assert r_gif.status_code == 200
    assert any("first frame" in w.lower() for w in r_gif.get_json()["warnings"])

    # Multi-frame MPO camera image
    Image.init()
    if "MPO" in Image.SAVE:
        b_mpo = io.BytesIO()
        rgb.save(b_mpo, format="MPO", save_all=True, append_images=[rgb.transpose(Image.FLIP_LEFT_RIGHT)])
        r_mpo = _post_img(client, b_mpo.getvalue(), filename="cam.jpg", method="svd", rank=8)
        assert r_mpo.status_code == 200
        assert any("mpo" in w.lower() or "primary frame" in w.lower() for w in r_mpo.get_json()["warnings"])

    # 16-bit grayscale TIFF (I;16), float32 TIFF (F), CMYK JPEG, 1-bit BMP/XBM, PGM, PBM, empty extension
    a16 = np.linspace(0, 65535, 48 * 64, dtype=np.uint16).reshape(48, 64)
    b16 = io.BytesIO(); Image.fromarray(a16).save(b16, format="TIFF")
    r16 = _post_img(client, b16.getvalue(), filename="depth.tiff", method="svd", rank=8)
    assert r16.status_code == 200 and r16.get_json()["data"]["images"]["is_grayscale"] is True

    af = np.linspace(0, 1, 48 * 64, dtype=np.float32).reshape(48, 64)
    bf = io.BytesIO(); Image.fromarray(af).save(bf, format="TIFF")
    rf = _post_img(client, bf.getvalue(), filename="float.tif", method="svd", rank=8)
    assert rf.status_code == 200 and rf.get_json()["data"]["images"]["is_grayscale"] is True

    bc = io.BytesIO(); rgb.convert("CMYK").save(bc, format="JPEG")
    rc = _post_img(client, bc.getvalue(), filename="print.jpg", method="svd", rank=8)
    assert rc.status_code == 200 and rc.get_json()["data"]["dimensions"]["processed"]["mode"] == "RGB"

    b_xbm = io.BytesIO(); rgb.convert("1").save(b_xbm, format="XBM")
    r_xbm = _post_img(client, b_xbm.getvalue(), filename="mask.xbm", method="svd", rank=8)
    assert r_xbm.status_code == 200 and r_xbm.get_json()["data"]["images"]["is_grayscale"] is True

    b_pgm = io.BytesIO(); rgb.convert("L").save(b_pgm, format="PPM")
    r_pgm = _post_img(client, b_pgm.getvalue(), filename="gray.pgm", method="svd", rank=8)
    assert r_pgm.status_code == 200 and r_pgm.get_json()["data"]["images"]["is_grayscale"] is True

    # Pasted clipboard image without extension
    raw_png = _make_img_bytes(_synthetic_rgb(32, 32), fmt="PNG")
    r_noext = _post_img(client, raw_png, filename="pasted_image", method="svd", rank=8)
    assert r_noext.status_code == 200 and r_noext.get_json()["data"]["dimensions"]["original_upload"]["format"] == "PNG"


def test_postscript_and_heif_and_svg_handled_safely(client):
    r_eps = _post_img(client, b"%!PS-Adobe-3.0\nshowpage\n", filename="doc.png", method="svd", rank=5)
    assert r_eps.status_code == 415 and r_eps.get_json()["error"]["code"] == "unsupported_image_content"

    r_svg = _post_img(client, b"<svg xmlns='http://www.w3.org/2000/svg'></svg>", filename="vec.svg", method="svd", rank=5)
    assert r_svg.status_code == 415 and "vector" in r_svg.get_json()["error"]["message"].lower()

    r_heic = _post_img(client, b"\x00\x00\x00\x18ftypheic\x00\x00\x00\x00mif1heic", filename="iphone.heic", method="svd", rank=5)
    assert r_heic.status_code in (415, 422)
    assert "heic" in r_heic.get_json()["error"]["message"].lower() or "pillow-heif" in r_heic.get_json()["error"]["message"].lower()


def test_grayscale_image_preserved_as_single_channel(client):
    arr = _synthetic_gray(64, 96)
    raw = _make_img_bytes(arr, fmt="PNG")
    r = _post_img(client, raw, filename="gray.png", method="svd", rank=10)
    assert r.status_code == 200, r.get_json()
    d = r.get_json()["data"]
    assert d["dimensions"]["processed"] == {"width": 96, "height": 64, "channels": 1, "mode": "L"}
    assert d["images"]["is_grayscale"] is True
    assert list(d["rank"]["channel_ranks"].keys()) == ["Gray"]
    im_out = Image.open(io.BytesIO(_decode_data_uri_png(d["images"]["reconstruction_download_png"])))
    assert im_out.size == (96, 64) and im_out.mode == "L"


def test_rgba_transparency_flattened_with_warning(client):
    arr = np.zeros((40, 40, 4), dtype=np.uint8)
    arr[:, :, 0] = 200
    arr[:, :, 3] = 128
    raw = _make_img_bytes(arr, fmt="PNG")
    r = _post_img(client, raw, filename="alpha.png", method="svd", rank=10)
    assert r.status_code == 200
    assert any("alpha" in w.lower() or "transparen" in w.lower() for w in r.get_json()["warnings"])


# ------------------------------------------------------------------ mathematical correctness
def test_svd_low_rank_vs_full_rank_and_zero_error_psnr_json_safe(client):
    arr = _synthetic_rgb(60, 80, seed=12)
    raw = _make_img_bytes(arr, fmt="PNG")
    prev_mse = float("inf")
    prev_energy = -1.0
    for k in (1, 10, 30, 60):
        r = _post_img(client, raw, filename="test.png", method="svd", rank=k)
        assert r.status_code == 200, r.get_json()
        text = r.get_data(as_text=True)
        assert "Infinity" not in text and "NaN" not in text
        d = r.get_json()["data"]
        mse = d["metrics"]["mse"]
        energy = d["metrics"]["retained_energy"]
        assert mse <= prev_mse + 1e-12
        assert energy >= prev_energy - 1e-12
        prev_mse, prev_energy = mse, energy
        if k == 60:
            assert mse < 1e-28
            assert d["metrics"]["psnr_db"] is None
            assert d["metrics"]["psnr_infinite"] is True
            assert d["metrics"]["perfect_reconstruction"] is True
            assert d["metrics"]["ssim"] == pytest.approx(1.0, abs=1e-9)
            assert energy == pytest.approx(1.0, abs=1e-9)


def test_mse_rmse_psnr_match_manual_unclipped_formula(client):
    arr = _synthetic_gray(50, 70)
    raw = _make_img_bytes(arr, fmt="PNG")
    k = 8
    r = _post_img(client, raw, filename="g.png", method="svd", rank=k)
    d = r.get_json()["data"]
    A = arr.astype(np.float64) / 255.0
    u, s, vt = np.linalg.svd(A, full_matrices=False)
    A_hat = (u[:, :k] * s[:k]) @ vt[:k, :]
    expected_mse = float(np.mean((A - A_hat) ** 2))
    expected_rmse = math.sqrt(expected_mse)
    expected_psnr = 10.0 * math.log10(1.0 / expected_mse)
    expected_energy = float(np.sum(s[:k] ** 2) / np.sum(s ** 2))

    assert d["metrics"]["mse"] == pytest.approx(expected_mse, rel=1e-9)
    assert d["metrics"]["rmse"] == pytest.approx(expected_rmse, rel=1e-9)
    assert d["metrics"]["psnr_db"] == pytest.approx(expected_psnr, rel=1e-9)
    assert d["metrics"]["retained_energy"] == pytest.approx(expected_energy, rel=1e-9)
    # Clipping cannot increase MSE
    assert d["metrics_display_clipped"]["mse"] <= d["metrics"]["mse"] + 1e-12


def test_ssim_properties():
    a = _synthetic_gray(48, 48).astype(np.float64) / 255.0
    b = np.clip(a + 0.05, 0, 1)
    assert compute_ssim(a, a) == pytest.approx(1.0, abs=1e-12)
    assert compute_ssim(a, b) == pytest.approx(compute_ssim(b, a), abs=1e-12)
    assert 0.0 < compute_ssim(a, b) < 1.0
    # Tiny image fallback (< 3 px)
    tiny = np.array([[0.2, 0.8], [0.4, 0.6]])
    assert compute_ssim(tiny, tiny) == pytest.approx(1.0)


def test_representation_size_math_and_honest_expansion_warning(client):
    arr = _synthetic_rgb(100, 100)
    raw = _make_img_bytes(arr, fmt="PNG")
    # Break-even rank on 100x100 is floor(10000 / 201) = 49
    d_small = _post_img(client, raw, filename="sq.png", method="svd", rank=10).get_json()["data"]
    assert d_small["storage"]["original_scalars"] == 100 * 100 * 3
    assert d_small["storage"]["low_rank_scalars"] == 10 * (100 + 100 + 1) * 3
    assert d_small["storage"]["reduces_scalar_count"] is True
    assert d_small["rank"]["break_even_rank"] == 49

    r_big = _post_img(client, raw, filename="sq.png", method="svd", rank=80)
    d_big = r_big.get_json()["data"]
    assert d_big["storage"]["low_rank_scalars"] == 80 * 201 * 3
    assert d_big["storage"]["reduces_scalar_count"] is False
    assert d_big["storage"]["estimated_scalar_change_pct"] < 0
    assert any("more than" in w.lower() for w in r_big.get_json()["warnings"])


def test_constant_image_rank_and_zero_energy_division(client):
    arr = np.full((32, 32), 0, dtype=np.uint8)
    r = _post_img(client, _make_img_bytes(arr, "PNG"), filename="black.png", method="svd", rank=5)
    assert r.status_code == 200
    d = r.get_json()["data"]
    assert d["rank"]["original_matrix_rank"] == 0
    assert d["metrics"]["retained_energy"] == 1.0
    assert d["metrics"]["psnr_infinite"] is True


# ------------------------------------------------------------------ Fashion-MNIST PCA (Method A)
def test_fashion_pca_method_returns_three_images_and_warns(client, requires_fashion):
    arr = _synthetic_rgb(100, 120)
    raw = _make_img_bytes(arr, fmt="JPEG")
    r = _post_img(client, raw, filename="garment.jpg", method="fashion_pca", rank=40, aspect_pad="true", invert="false")
    assert r.status_code == 200, r.get_json()
    d = r.get_json()["data"]
    assert d["method"] == "fashion_pca"
    assert d["dimensions"]["processed"] == {"width": 28, "height": 28, "channels": 1, "mode": "L"}
    assert d["dimensions"]["original_upload"]["width"] == 120
    assert d["images"]["original_display"] and d["images"]["model_input"] and d["images"]["reconstruction"]
    assert d["rank"]["original_matrix_rank"] is None
    assert "predicted_class" not in d and "classification" not in d
    assert any("not suitable for general-purpose photographs" in w.lower() for w in r.get_json()["warnings"])


def test_fashion_pca_rejects_rank_above_fitted_components(client, requires_fashion):
    raw = _make_img_bytes(_synthetic_gray(40, 40), fmt="PNG")
    r = _post_img(client, raw, filename="x.png", method="fashion_pca", rank=250)
    assert r.status_code == 422 and r.get_json()["error"]["field"] == "rank"


# ------------------------------------------------------------------ security & validation
@pytest.mark.parametrize("raw, name, status, code", [
    (b"hello world", "note.txt", 415, "unsupported_file_type"),
    (b"<svg xmlns='http://www.w3.org/2000/svg'></svg>", "pic.svg", 415, "unsupported_file_type"),
    (b"", "empty.png", 422, "empty_file"),
    (b"MZ\x90\x00\x03\x00\x00\x00" + b"x" * 200, "evil.png", 415, "unsupported_image_content"),
    (b"\x7fELF" + b"x" * 200, "evil.jpg", 415, "unsupported_image_content"),
    (b"not actually a png at all", "corrupt.png", 422, "corrupt_image"),
    (b"\x89PNG\r\n\x1a\n" + b"\x00" * 30, "trunc.png", 422, "corrupt_image"),
])
def test_invalid_and_disguised_images_rejected(client, raw, name, status, code):
    r = _post_img(client, raw, filename=name, method="svd", rank=5)
    assert r.status_code == status, r.get_json()
    assert r.get_json()["error"]["code"] == code
    assert "Traceback" not in r.get_data(as_text=True)


def test_extension_format_mismatch_decodes_real_format_with_warning(client):
    png_bytes = _make_img_bytes(_synthetic_gray(24, 24), fmt="PNG")
    r = _post_img(client, png_bytes, filename="actually_png.jpg", method="svd", rank=5)
    assert r.status_code == 200, r.get_json()
    assert r.get_json()["data"]["dimensions"]["original_upload"]["format"] == "PNG"
    assert any("did not match" in w.lower() and "png" in w.lower() for w in r.get_json()["warnings"])

    webp_bytes = _make_img_bytes(_synthetic_rgb(24, 24), fmt="WEBP")
    r2 = _post_img(client, webp_bytes, filename="actually_webp.png", method="svd", rank=5)
    assert r2.status_code == 200
    assert r2.get_json()["data"]["dimensions"]["original_upload"]["format"] == "WEBP"
    assert any("did not match" in w.lower() and "webp" in w.lower() for w in r2.get_json()["warnings"])


@pytest.mark.parametrize("bad_rank", ["0", "-3", "999", "1.5", "abc"])
def test_invalid_ranks_rejected(client, bad_rank):
    raw = _make_img_bytes(_synthetic_gray(32, 32), fmt="PNG")
    r = _post_img(client, raw, filename="ok.png", method="svd", rank=bad_rank)
    assert r.status_code == 422 and r.get_json()["error"]["field"] == "rank"


def test_oversized_upload_and_pixel_limits_enforced():
    c = make_app(max_image_upload_bytes=2048, max_image_pixels=2500, max_image_raw_dim=80).test_client()
    big_bytes = _make_img_bytes(_synthetic_rgb(120, 120), fmt="PNG")
    assert len(big_bytes) > 2048
    r_bytes = _post_img(c, big_bytes, filename="big.png", method="svd", rank=5)
    assert r_bytes.status_code == 413 and r_bytes.get_json()["error"]["code"] == "file_too_large"

    small_high_dim = _make_img_bytes(np.zeros((100, 30), dtype=np.uint8), fmt="PNG")
    assert len(small_high_dim) <= 2048
    r_dim = _post_img(c, small_high_dim, filename="tall.png", method="svd", rank=5)
    assert r_dim.status_code == 413 and r_dim.get_json()["error"]["code"] in {"image_dimensions_too_large", "image_too_many_pixels"}


def test_resize_above_processing_limit_warns_explicitly():
    c = make_app(max_image_dimension=64, max_svd_rank=64).test_client()
    raw = _make_img_bytes(_synthetic_rgb(120, 160), fmt="PNG")
    r = _post_img(c, raw, filename="large.png", method="svd", rank=16)
    assert r.status_code == 200, r.get_json()
    d = r.get_json()["data"]
    assert d["dimensions"]["original_upload"]["width"] == 160
    assert d["dimensions"]["processed"]["width"] == 64 and d["dimensions"]["processed"]["height"] == 48
    assert d["dimensions"]["was_resized"] is True
    assert any("resized" in w.lower() and "64" in w for w in r.get_json()["warnings"])


# ------------------------------------------------------------------ privacy, metadata & concurrency
def _snapshot(root: Path) -> set[str]:
    return {str(p) for p in root.rglob("*") if p.is_file() and "__pycache__" not in p.parts and ".venv" not in p.parts}


def test_image_upload_privacy_and_metadata_stripping(client, tmp_path, monkeypatch, caplog):
    secret = "ultra-secret-exif-marker-4821"
    raw = _make_img_bytes(_synthetic_rgb(48, 48), fmt="JPEG", exif=True)
    assert secret.encode() in raw
    root = Path(__file__).resolve().parent.parent
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    before_proj, before_tmp = _snapshot(root), _snapshot(tmp_path)
    with caplog.at_level("DEBUG"):
        r = _post_img(client, raw, filename=f"{secret}.jpg", method="svd", rank=12)
    assert r.status_code == 200
    assert r.get_json()["metadata"]["cache_hit"] is False
    assert _snapshot(root) == before_proj
    assert _snapshot(tmp_path) == before_tmp
    assert secret not in caplog.text
    out_png = _decode_data_uri_png(r.get_json()["data"]["images"]["reconstruction_download_png"])
    assert secret.encode() not in out_png
    assert _png_chunk_types(out_png) == [b"IHDR", b"IDAT", b"IEND"]


def test_concurrent_image_compression_returns_503_busy(client):
    slot = client.application.extensions["dimenlab"].slot
    started, release = threading.Event(), threading.Event()

    def hold():
        with slot.acquire():
            started.set()
            release.wait(5)

    t = threading.Thread(target=hold)
    t.start()
    try:
        assert started.wait(5)
        raw = _make_img_bytes(_synthetic_gray(32, 32), fmt="PNG")
        r = _post_img(client, raw, filename="c.png", method="svd", rank=5)
        assert r.status_code == 503 and r.get_json()["error"]["code"] == "busy"
    finally:
        release.set()
        t.join()


# ------------------------------------------------------------------ samples, npz & report exports
def test_samples_listing_and_traversal_blocked(client):
    samples = client.get("/api/images/samples").get_json()["data"]["samples"]
    assert len(samples) >= 4
    ids = {s["id"] for s in samples}
    assert "architecture" in ids and "grayscale_target" in ids
    r = client.post("/api/images/compress", json={"sample_id": "grayscale_target", "method": "svd", "rank": 20})
    assert r.status_code == 200 and r.get_json()["metadata"]["is_sample"] is True
    bad = client.post("/api/images/compress", json={"sample_id": "../../config.py", "method": "svd", "rank": 5})
    assert bad.status_code == 404


def test_npz_export_round_trip(client):
    arr = _synthetic_rgb(48, 64)
    raw = _make_img_bytes(arr, fmt="PNG")
    r = client.post("/api/images/compress/export-npz",
                    data={"file": (io.BytesIO(raw), "a.png"), "method": "svd", "rank": "12"},
                    content_type="multipart/form-data")
    assert r.status_code == 200 and r.mimetype == "application/octet-stream"
    assert "dimenlab_svd_rank12.npz" in r.headers["Content-Disposition"]
    with np.load(io.BytesIO(r.data), allow_pickle=False) as z:
        assert int(z["rank"]) == 12
        assert z["U_R"].shape == (48, 12) and z["S_R"].shape == (12,) and z["Vt_R"].shape == (12, 64)
        rec_r = (z["U_R"] * z["S_R"]) @ z["Vt_R"]
        assert rec_r.shape == (48, 64)


def test_image_compression_report_and_metrics_export(client):
    raw = _make_img_bytes(_synthetic_rgb(40, 40), fmt="PNG")
    res = _post_img(client, raw, filename="r.png", method="svd", rank=10).get_json()["data"]
    slim = {k: v for k, v in res.items() if k not in {"images", "spectrum"}}
    assert client.post("/api/export/config_json", json={"result": slim}).status_code == 200
    mcsv = client.post("/api/export/metrics_csv", json={"result": slim})
    assert mcsv.status_code == 200 and "ssim" in mcsv.get_data(as_text=True)
    rep = client.post("/api/export/report", data={"payload": json.dumps(slim)})
    assert rep.status_code == 200 and "Truncated SVD" in rep.get_data(as_text=True)
    # Embedding CSV is not applicable to image compression
    assert client.post("/api/export/embedding_csv", json={"result": slim}).status_code == 422
