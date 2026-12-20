"""Real UMAP runs. Skipped automatically unless the optional ``umap-learn`` package is installed
(``pip install -r requirements-optional.txt``); the core suite never needs it."""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("umap", reason="optional dependency umap-learn is not installed")


def post(client, path, **body):
    return client.post(path, json=body)


def test_health_reports_umap_available(client):
    assert client.get("/api/health").get_json()["data"]["umap_available"] is True


def test_umap_run_on_digits_separates_classes_and_reports_honest_metrics(client):
    r = post(client, "/api/reduce/umap", dataset="digits", sample_size=400, n_neighbors=15, min_dist=0.1, seed=3)
    assert r.status_code == 200, r.get_json()
    d = r.get_json()["data"]
    assert len(d["points"]["x"]) == 400
    m = d["metrics"]
    assert 0.8 < m["trustworthiness"] <= 1.0
    assert not {"explained_variance", "reconstruction_mse", "classification_accuracy"} & set(m)      # like t-SNE: no linear model
    assert {"explained_variance", "reconstruction_mse"} <= set(d["not_applicable"])


def test_umap_is_reproducible_for_a_fixed_seed(client):
    kw = dict(dataset="iris", sample_size=100, n_neighbors=10, seed=5)
    a = post(client, "/api/reduce/umap", **kw).get_json()["data"]["points"]
    client.application.extensions["dimenlab"].cache.clear()
    b = post(client, "/api/reduce/umap", **kw).get_json()["data"]["points"]
    # UMAP runs single-threaded here when a seed is given, so equal seeds give equal maps (up to float noise)
    np.testing.assert_allclose(a["x"], b["x"], rtol=1e-3, atol=1e-3)


def test_umap_3d_and_validation(client):
    d = post(client, "/api/reduce/umap", dataset="iris", sample_size=90, n_neighbors=10, n_components=3).get_json()["data"]
    assert len(d["points"]["z"]) == 90
    bad = post(client, "/api/reduce/umap", dataset="iris", sample_size=30, n_neighbors=60)
    assert bad.status_code == 422 and bad.get_json()["error"]["field"] == "n_neighbors"
    assert post(client, "/api/reduce/umap", dataset="iris", metric="bogus").status_code == 422


def test_three_way_comparison(client):
    r = post(client, "/api/compare", dataset="iris", sample_size=90, methods=["pca", "tsne", "umap"], perplexity=10, tsne_iter=300, n_neighbors=10, seed=2)
    assert r.status_code == 200, r.get_json()
    d = r.get_json()["data"]
    assert d["method_order"] == ["pca", "tsne", "umap"]
    umap = d["methods"]["umap"]
    assert umap["metrics"]["explained_variance"] is None and umap["metrics"]["reconstruction_mse"] is None
    assert 0 <= umap["metrics"]["trustworthiness"] <= 1


def test_umap_page_shows_the_lab_not_the_install_notice(client):
    html = client.get("/umap").get_data(as_text=True)
    assert 'id="run-btn"' in html


def test_no_future_warning_about_a_changing_default_layout(client):
    import inspect
    import warnings

    import umap
    from services.umap_service import _umap_class
    supported = "compatibility_layout" in inspect.signature(_umap_class()).parameters
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        d = post(client, "/api/reduce/umap", dataset="iris", sample_size=60, n_neighbors=10, seed=9).get_json()["data"]
    assert not [w for w in caught if "compatibility_layout" in str(w.message)], "UMAP's default-change warning must not reach users or logs"
    assert d["params"].get("compatibility_layout") is (True if supported else None)
