"""Resource protection, configuration and the optional-UMAP fallback."""
from __future__ import annotations

import threading

import pytest

from config import MIN_TSNE_ITER, PROFILES, Config
from tests.conftest import make_app
from utils.cache import BoundedCache
from utils.errors import BusyError, RateLimitError
from utils.limits import ComputeSlot, RateLimiter


# --------------------------------------------------------------- ComputeSlot
def test_compute_slot_is_exclusive_and_released_on_error():
    slot = ComputeSlot(cpu_threads=1)
    with slot.acquire():
        assert slot.is_busy()
        with pytest.raises(BusyError) as exc:
            with slot.acquire():
                pass
        assert exc.value.status == 503
    assert not slot.is_busy()
    with pytest.raises(RuntimeError):
        with slot.acquire():
            raise RuntimeError("boom")
    assert not slot.is_busy(), "slot must be released when the computation fails"


def test_busy_slot_gives_friendly_503_over_http(client):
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
        r = client.post("/api/reduce/pca", json={"dataset": "wine", "n_components": 3, "sample_size": 77, "seed": 987})
        assert r.status_code == 503 and r.get_json()["error"]["code"] == "busy"
        assert client.get("/api/health").get_json()["data"]["compute_busy"] is True
    finally:
        release.set()
        t.join()
    assert client.get("/api/health").get_json()["data"]["compute_busy"] is False


# --------------------------------------------------------------- RateLimiter
def test_rate_limiter_blocks_after_limit_and_is_per_client():
    rl = RateLimiter(per_minute=3)
    for _ in range(3):
        rl.check("a")
    with pytest.raises(RateLimitError) as exc:
        rl.check("a")
    assert exc.value.status == 429 and exc.value.details["retry_after"] >= 1
    rl.check("b")                                                    # other clients are unaffected


def test_rate_limiter_window_expires():
    rl = RateLimiter(per_minute=1, window_seconds=0.05)
    rl.check("a")
    with pytest.raises(RateLimitError):
        rl.check("a")
    import time
    time.sleep(0.08)
    rl.check("a")


def test_rate_limiter_memory_is_bounded():
    rl = RateLimiter(per_minute=5, max_clients=10)
    for i in range(200):
        rl.check(f"client-{i}")
    assert len(rl._hits) <= 10


def test_rate_limit_over_http_returns_429_json():
    c = make_app(rate_limit_per_minute=2).test_client()
    body = {"dataset": "iris", "n_components": 2, "sample_size": 30}
    assert c.post("/api/reduce/pca", json=body).status_code == 200
    assert c.post("/api/reduce/pca", json=body).status_code == 200
    r = c.post("/api/reduce/pca", json=body)
    assert r.status_code == 429 and r.get_json()["error"]["code"] == "rate_limited"
    assert c.get("/api/health").status_code == 200                   # read-only endpoints are not throttled


# --------------------------------------------------------------- BoundedCache
def test_bounded_cache_evicts_least_recently_used():
    c = BoundedCache(2)
    c.set("a", 1); c.set("b", 2)
    assert c.get("a") == 1                                           # touch a -> b is now the oldest
    c.set("c", 3)
    assert c.get("b") is None and c.get("a") == 1 and c.get("c") == 3 and len(c) == 2


def test_cache_key_is_order_independent_and_distinguishes_values():
    k = BoundedCache.make_key
    assert k("pca", "iris", {"a": 1, "b": 2}) == k("pca", "iris", {"b": 2, "a": 1})
    assert k("pca", "iris", {"a": 1}) != k("pca", "iris", {"a": 2})
    assert k("pca", "iris", {}) != k("tsne", "iris", {})


def test_get_or_compute_reports_hits():
    c = BoundedCache(4)
    calls = []
    assert c.get_or_compute("k", lambda: calls.append(1) or "v") == ("v", False)
    assert c.get_or_compute("k", lambda: calls.append(1) or "w") == ("v", True) and len(calls) == 1


# --------------------------------------------------------------------- config
def test_defaults_are_production_and_debug_cannot_be_enabled_there(monkeypatch):
    monkeypatch.setenv("DIMENLAB_DEBUG", "1")
    cfg = Config.from_env()
    assert cfg.env == "production" and cfg.debug is False
    monkeypatch.setenv("DIMENLAB_ENV", "development")
    assert Config.from_env().debug is True


def test_profiles_and_env_overrides(monkeypatch):
    assert Config.from_env().profile == "render"
    monkeypatch.setenv("DIMENLAB_PROFILE", "local")
    local = Config.from_env()
    assert local.max_upload_bytes == PROFILES["local"]["max_upload_bytes"] > PROFILES["render"]["max_upload_bytes"]
    monkeypatch.setenv("DIMENLAB_MAX_UPLOAD_ROWS", "123")
    assert Config.from_env().max_upload_rows == 123


def test_config_from_env_profile_override_applies_profile_defaults():
    local = Config.from_env(profile="local")
    assert local.profile == "local"
    assert local.max_image_dimension == PROFILES["local"]["max_image_dimension"]
    assert local.max_upload_bytes == PROFILES["local"]["max_upload_bytes"]


def test_invalid_profile_fails_loudly(monkeypatch):
    monkeypatch.setenv("DIMENLAB_PROFILE", "enterprise")
    with pytest.raises(ValueError, match="DIMENLAB_PROFILE"):
        Config.from_env()


def test_non_numeric_env_value_fails_loudly(monkeypatch):
    monkeypatch.setenv("DIMENLAB_MAX_UPLOAD_ROWS", "lots")
    with pytest.raises(ValueError):
        Config.from_env()


def test_tsne_iteration_floor_cannot_be_configured_away(monkeypatch):
    monkeypatch.setenv("DIMENLAB_MAX_TSNE_ITER", "100")
    with pytest.raises(ValueError):
        Config.from_env()
    monkeypatch.delenv("DIMENLAB_MAX_TSNE_ITER")
    for profile in PROFILES.values():
        assert profile["default_tsne_iter"] >= MIN_TSNE_ITER and profile["max_tsne_iter"] >= profile["default_tsne_iter"]


def test_public_limits_expose_no_paths_or_secrets(client):
    limits = client.get("/api/limits").get_json()["data"]
    text = str(limits)
    assert "/home" not in text and "data_dir" not in limits and "secret" not in text.lower()
    assert limits["min_tsne_iter"] == MIN_TSNE_ITER


def test_no_hardcoded_secret_key(app):
    assert not app.config.get("SECRET_KEY"), "the app is stateless and sets no session secret"


# ------------------------------------------------------------------------ UMAP
def test_umap_missing_dependency_is_a_clear_501_not_a_crash(client, monkeypatch):
    from services import umap_service
    monkeypatch.setattr(umap_service, "is_available", lambda: False)
    r = client.post("/api/reduce/umap", json={"dataset": "iris"})
    err = r.get_json()["error"]
    assert r.status_code == 501 and err["code"] == "umap_not_installed" and "requirements-optional.txt" in err["message"]
    assert client.get("/api/health").get_json()["data"]["umap_available"] is False
    page = client.get("/umap")
    assert page.status_code == 200                                   # page still renders and explains how to enable UMAP
    assert client.post("/api/compare", json={"dataset": "iris", "sample_size": 60, "methods": ["pca", "umap"]}).status_code in (422, 501)


def test_core_app_never_imports_umap_at_startup():
    """UMAP/numba are optional and slow to import: a plain start must not touch them."""
    import subprocess
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    code = ("import sys; sys.path.insert(0, sys.argv[1]); from app import create_app; from config import Config; "
            "create_app(Config.from_env()); print('umap' in sys.modules, 'numba' in sys.modules)")
    out = subprocess.run([sys.executable, "-I", "-c", code, str(root)], capture_output=True, text=True, cwd=str(root), timeout=120)
    assert out.returncode == 0, out.stderr[-500:]
    assert out.stdout.split()[-2:] == ["False", "False"]
