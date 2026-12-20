"""Application startup, routing, response envelope, security headers and error hygiene."""
from __future__ import annotations

import pytest

from tests.conftest import make_app

PAGES = ["/", "/datasets", "/pca", "/tsne", "/umap", "/comparison", "/reconstruction", "/image-compression", "/custom", "/learn", "/about"]
ENVELOPE = {"success", "data", "metadata", "warnings", "error"}


def test_app_starts_without_debug_in_production(app):
    assert app.debug is False
    assert app.config["MAX_CONTENT_LENGTH"] > 0


@pytest.mark.parametrize("path", PAGES)
def test_every_page_renders(client, path):
    r = client.get(path)
    assert r.status_code == 200
    assert b"DimenLab" in r.data
    assert r.mimetype == "text/html"


def test_health_endpoint(client):
    r = client.get("/api/health")
    body = r.get_json()
    assert r.status_code == 200
    assert set(body) == ENVELOPE and body["success"] is True and body["error"] is None
    assert body["data"]["status"] == "ok"
    assert isinstance(body["data"]["umap_available"], bool)


def test_unknown_api_route_is_json_404(client):
    r = client.get("/api/nope")
    assert r.status_code == 404
    body = r.get_json()
    assert set(body) == ENVELOPE and body["success"] is False and body["error"]["code"]


def test_unknown_page_is_html_404(client):
    r = client.get("/definitely-missing")
    assert r.status_code == 404 and r.mimetype == "text/html"


def test_security_headers_present(client):
    h = client.get("/").headers
    csp = h["Content-Security-Policy"]
    assert "default-src 'self'" in csp and "script-src 'self'" in csp and "frame-ancestors 'none'" in csp
    assert "'unsafe-inline'" not in csp.split("script-src")[1].split(";")[0]
    assert h["X-Content-Type-Options"] == "nosniff"
    assert h["Referrer-Policy"]


def test_pages_have_no_inline_scripts_or_handlers(client):
    import re
    for path in PAGES:
        html = client.get(path).get_data(as_text=True)
        assert not re.search(r"<script(?![^>]*\bsrc=)[^>]*>\s*\S", html), f"inline script on {path}"
        assert not re.search(r"\son[a-z]+\s*=\s*[\"']", html), f"inline event handler on {path}"


def test_datasets_listing_and_summary(client):
    listing = client.get("/api/datasets").get_json()["data"]["datasets"]
    ids = {d["id"] for d in listing}
    assert {"iris", "wine", "digits", "breast_cancer", "swiss_roll", "s_curve", "blobs", "fashion_mnist"} <= ids
    s = client.get("/api/datasets/iris/summary?sample=60&seed=1").get_json()["data"]
    assert s["rows_in_view"] == 60 and s["features"] == 4 and s["classes"] == 3
    assert sum(c["count"] for c in s["class_distribution"]) == 60


def test_class_filter_and_unknown_dataset(client):
    s = client.get("/api/datasets/iris/summary?sample=100&classes=0,1").get_json()["data"]
    assert {c["label"] for c in s["class_distribution"] if c["count"]} == {0, 1}
    r = client.get("/api/datasets/not_a_dataset/summary")
    assert r.status_code == 404 and r.get_json()["success"] is False


def test_row_lookup_and_preview(client):
    row = client.get("/api/datasets/iris/rows/iris-0").get_json()["data"]
    assert row["label_name"] == "setosa" and len(row["features"]) == 4
    assert client.get("/api/datasets/iris/rows/iris-9999").status_code == 404
    prev = client.get("/api/datasets/iris/preview?sample=10").get_json()["data"]
    assert len(prev["rows"]) == 10 and prev["columns"][0]


def test_unhandled_exception_returns_friendly_json_without_traceback(monkeypatch):
    app = make_app()
    import routes.api as api_module

    def boom(*a, **k):
        raise RuntimeError("secret internal detail /home/user/x.py")

    monkeypatch.setattr(api_module.pca_service, "run_pca", boom)
    app.config["PROPAGATE_EXCEPTIONS"] = False
    r = app.test_client().post("/api/reduce/pca", json={"dataset": "iris"})
    assert r.status_code == 500
    text = r.get_data(as_text=True)
    assert "secret internal detail" not in text and "Traceback" not in text and "/home/user" not in text
    assert r.get_json()["error"]["code"]


def test_malformed_and_non_object_json_rejected(client):
    r = client.post("/api/reduce/pca", data="{not json", content_type="application/json")
    assert r.status_code in (400, 415, 422)
    assert r.get_json()["success"] is False
    r = client.post("/api/reduce/pca", json=[1, 2, 3])
    assert r.status_code in (400, 422)


def test_oversized_body_rejected(client):
    big = b"x" * (6 * 1024 * 1024)
    r = client.post("/api/reduce/pca", data=big, content_type="application/json")
    assert r.status_code == 413


def test_every_page_loads_the_app_shell_exactly_once(client):
    """Regression: About and the 404 page used to load no script, so the theme toggle and mobile menu did nothing there."""
    import re
    paths = ["/", "/datasets", "/pca", "/tsne", "/umap", "/comparison", "/reconstruction", "/image-compression", "/custom", "/learn", "/about", "/this-page-does-not-exist"]
    for path in paths:
        html = client.get(path).get_data(as_text=True)
        shell = re.findall(r'<script type="module" src="/static/js/app\.js"></script>', html)
        assert len(shell) == 1, f"{path}: app.js module tag appears {len(shell)} times"


def test_dataset_counts_quoted_in_page_copy_match_the_registry(client):
    """The Dashboard and About pages say how many datasets sit beside Fashion-MNIST; keep that wording tied to the real list."""
    n_other = len(client.get("/api/datasets").get_json()["data"]["datasets"]) - 1
    words = {7: "seven", 8: "eight", 6: "six", 5: "five"}
    assert n_other in words, f"update the page copy: there are now {n_other} other datasets"
    assert f"{words[n_other]} other built-in datasets" in client.get("/").get_data(as_text=True)
    assert f"{words[n_other].capitalize()} more built-in datasets" in client.get("/about").get_data(as_text=True)
