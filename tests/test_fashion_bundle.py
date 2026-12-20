"""Tests that use the bundled Fashion-MNIST sample (3 MB, committed to the repo). They skip if it is absent.

They never download anything and never need the full 70,000-image dataset.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.usefixtures("requires_fashion")

ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------- the sample
def test_bundled_sample_matches_its_metadata_and_credits(app):
    meta = json.loads((ROOT / "data/metadata/fashion_mnist.json").read_text())
    npz = np.load(app.extensions["dimenlab"].cfg.fashion_sample_path, allow_pickle=False)     # no pickle, ever
    X, y = npz["X"], npz["y"]
    assert X.shape[1] == 784 and X.dtype == np.uint8 and len(X) == len(y) == 7000
    assert set(np.unique(y)) == set(range(10)) and (np.bincount(y) == 700).all()
    assert meta["license"].upper().startswith("MIT") and "zalando" in json.dumps(meta).lower()
    credits = (ROOT / "DATASET_CREDITS.md").read_text()
    assert "Fashion-MNIST" in credits and "Zalando" in credits and "MIT" in credits and "7,000" in credits


def test_datasets_endpoint_never_overstates_the_bundled_subset(client):
    listing = client.get("/api/datasets").get_json()["data"]["datasets"]
    fm = next(d for d in listing if d["id"] == "fashion_mnist")
    assert fm["features"] == 784 and fm["classes"] == 10
    assert fm["rows"] == 7000                                                  # what the app really uses
    assert fm["full_source"]["total"] == 70000 and fm["full_source"]["train"] == 60000      # official size, labelled as such
    assert fm["sample"] == {"fit_total": 5000, "heldout_total": 2000}
    summary = client.get("/api/datasets/fashion_mnist/summary").get_json()["data"]
    assert summary["rows_available"] == 7000 and summary["image_shape"] == [28, 28]


# ------------------------------------------------------------- live PCA on Fashion
def test_fashion_pca_live_matches_scikit_learn(client, app):
    from sklearn.decomposition import PCA
    r = client.post("/api/reduce/pca", json={"dataset": "fashion_mnist", "n_components": 50, "sample_size": 500, "seed": 42, "scaling": "none"})
    assert r.status_code == 200, r.get_json()
    d = r.get_json()["data"]
    assert d["dimensions"]["original"] == 784 and d["dimensions"]["output"] == 50
    assert d["metrics"]["feature_reduction_pct"] == pytest.approx((1 - 50 / 784) * 100, abs=1e-3)
    assert 0.5 < d["metrics"]["total_explained_variance"] < 1.0 and d["metrics"]["reconstruction_mse"] > 0
    ev = np.array(d["variance"]["explained_variance_ratio"])
    assert len(ev) == 50 and (np.diff(ev) <= 1e-9).all()


# -------------------------------------------------------------- reconstruction
def reconstruct(client, **kw):
    return client.post("/api/reconstruct", json=kw)


def test_reconstruction_error_shrinks_as_components_grow(client):
    mses = []
    for k in (5, 20, 60, 120):
        d = reconstruct(client, split="heldout", index=3, n_components=k).get_json()["data"]
        mses.append(d["metrics"]["dataset_mse_heldout"])
    assert mses == sorted(mses, reverse=True) and mses[-1] > 0


def test_in_sample_vs_heldout_are_labelled_and_distinct(client):
    a = reconstruct(client, split="fit", index=0, n_components=60).get_json()["data"]
    b = reconstruct(client, split="heldout", index=0, n_components=60).get_json()["data"]
    assert "In-sample" in a["split_label"] and "Held-out" in b["split_label"]
    assert a["row_id"].startswith("train-") and b["row_id"].startswith("test-")
    assert a["metrics"]["dataset_mse_fit"] < a["metrics"]["dataset_mse_heldout"]           # held-out error is honest, not lower


def test_image_mse_is_unclipped_and_matches_manual_formula(client, app):
    from services.reconstruction import load_fashion_arrays, load_fashion_model
    cfg = app.extensions["dimenlab"].cfg
    d = reconstruct(client, split="heldout", index=7, n_components=10).get_json()["data"]
    arrays, model = load_fashion_arrays(cfg.fashion_sample_path), load_fashion_model(cfg)
    pos = [i for i in range(len(arrays["y"])) if arrays["split"][i] == 1][7]
    x = (arrays["X"][pos].astype(np.float32) / 255.0)[None, :]
    x_hat = model.pca.inverse_transform(model.pca.transform(x, 10), 10)
    assert d["metrics"]["image_mse"] == pytest.approx(float(np.mean((x - x_hat) ** 2)), rel=1e-4)


def test_index_wraps_and_class_filter_works(client):
    d = reconstruct(client, split="heldout", **{"class": 3}, index=0, n_components=30).get_json()["data"]
    assert d["label"] == 3 and d["class_name"] == "Dress" and d["count"] > 0
    wrapped = reconstruct(client, split="heldout", **{"class": 3}, index=d["count"], n_components=30).get_json()["data"]
    assert wrapped["index"] == 0 and wrapped["row_id"] == d["row_id"]


def test_gallery_returns_requested_ks_sorted(client):
    d = reconstruct(client, split="fit", index=1, n_components=20, gallery_ks=[60, 5, 20, 5]).get_json()["data"]
    assert [g["k"] for g in d["gallery"]] == [5, 20, 60]
    assert d["gallery"][0]["image_mse"] > d["gallery"][-1]["image_mse"]


@pytest.mark.parametrize("body, field", [
    ({"n_components": 0}, "n_components"), ({"n_components": 5000}, "n_components"),
    ({"split": "train"}, "split"), ({"class": 12}, "class"), ({"index": -1}, "index"), ({"gallery_ks": [0]}, "gallery_ks"),
])
def test_reconstruction_validation(client, body, field):
    r = reconstruct(client, **body)
    assert r.status_code == 422, r.get_json()
    assert r.get_json()["error"]["field"] == field


# ------------------------------------------------------------ precomputed demos
@pytest.mark.parametrize("demo_id", ["fashion_pca", "fashion_tsne", "fashion_compare"])
def test_demos_are_labelled_precomputed_with_provenance(client, demo_id):
    body = client.get(f"/api/demo/{demo_id}").get_json()
    assert body["metadata"]["mode"] == "precomputed"
    d = body["data"]
    assert d["mode"] == "precomputed" and d["provenance"]["hardware"] and d["provenance"]["libraries"]["scikit-learn"]


def test_pca_demo_numbers_are_internally_consistent(client):
    d = client.get("/api/demo/fashion_pca").get_json()["data"]
    cum = d["variance"]["cumulative"]
    k = d["dimensions"]["output"]
    assert k == 120 and d["metrics"]["total_explained_variance"] == pytest.approx(cum[k - 1], abs=1e-4)   # variance kept by the first 120 PCs
    assert d["dimensions"]["original"] == 784 and d["metrics"]["feature_reduction_pct"] == pytest.approx(84.69, abs=0.01)
    assert d["metrics"]["reconstruction_mse_heldout"] > d["metrics"]["reconstruction_mse"]       # held-out worse than in-sample


def test_tsne_demo_has_no_fabricated_pca_metrics(client):
    d = client.get("/api/demo/fashion_tsne").get_json()["data"]
    assert not {"explained_variance", "reconstruction_mse", "classification_accuracy"} & set(d["metrics"])
    assert np.isfinite(d["metrics"]["kl_divergence"]) and d["metrics"]["kl_divergence"] < 1e6


def test_unknown_demo_is_404(client):
    assert client.get("/api/demo/../../etc/passwd").status_code == 404
    assert client.get("/api/demo/nope").get_json()["error"]["code"] == "unknown_demo"
