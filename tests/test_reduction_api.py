"""PCA / t-SNE / comparison endpoints on small built-in datasets (Iris, Wine) - deterministic and fast."""
from __future__ import annotations

import numpy as np
import pytest
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from config import MIN_TSNE_ITER


def post(client, path, **body):
    return client.post(path, json=body)


def data_of(resp):
    body = resp.get_json()
    assert resp.status_code == 200, body
    assert body["success"] is True
    return body["data"]


# -------------------------------------------------------------------------- PCA
def test_pca_iris_shapes_and_variance(client):
    d = data_of(post(client, "/api/reduce/pca", dataset="iris", n_components=4, sample_size=150, seed=1, scaling="none"))
    assert len(d["points"]["x"]) == len(d["points"]["y"]) == len(d["points"]["labels"]) == 150
    evr = np.array(d["variance"]["explained_variance_ratio"])
    cum = np.array(d["variance"]["cumulative"])
    assert (evr > 0).all() and evr.sum() <= 1 + 1e-6
    assert (np.diff(evr) <= 1e-9).all()                       # components sorted by variance
    assert (np.diff(cum) >= 0).all() and cum[-1] == pytest.approx(1.0, abs=1e-4)
    assert d["metrics"]["total_explained_variance"] == pytest.approx(cum[-1], abs=1e-4)
    ref = PCA(n_components=4, svd_solver="full").fit(load_iris().data).explained_variance_ratio_
    np.testing.assert_allclose(evr, ref, atol=1e-4)           # raw (unscaled) Iris: PC1 ~ 92.5 %


def test_pca_default_scaling_for_tabular_data_is_standardisation(client):
    """Without an explicit choice, tabular data is standardised (PC1 ~ 73 % for Iris) - and that must be reported."""
    d = data_of(post(client, "/api/reduce/pca", dataset="iris", n_components=4, sample_size=150, seed=1))
    X = load_iris().data
    ref = PCA(n_components=4, svd_solver="full").fit(StandardScaler().fit_transform(X)).explained_variance_ratio_
    np.testing.assert_allclose(d["variance"]["explained_variance_ratio"], ref, atol=1e-4)
    assert "standard" in str(d["preprocessing"]).lower()


@pytest.mark.parametrize("scaling", ["none", "standard"])
def test_pca_reconstruction_mse_matches_direct_computation(client, scaling):
    """MSE is measured in the ORIGINAL feature units, whether or not features were scaled before PCA."""
    X = load_iris().data
    d = data_of(post(client, "/api/reduce/pca", dataset="iris", n_components=2, sample_size=150, seed=1, scaling=scaling))
    if scaling == "standard":
        sc = StandardScaler().fit(X)
        pca = PCA(n_components=2, svd_solver="full").fit(sc.transform(X))
        recon = sc.inverse_transform(pca.inverse_transform(pca.transform(sc.transform(X))))
    else:
        pca = PCA(n_components=2, svd_solver="full").fit(X)
        recon = pca.inverse_transform(pca.transform(X))
    expected = float(np.mean((X - recon) ** 2))
    assert d["metrics"]["reconstruction_mse"] == pytest.approx(expected, rel=1e-3)
    assert d["metrics"]["reconstruction_mse_scope"]                         # in-sample vs held-out is always labelled


def test_pca_mse_falls_as_components_grow(client):
    mses = [data_of(post(client, "/api/reduce/pca", dataset="iris", n_components=k, sample_size=150, seed=1))["metrics"]["reconstruction_mse"]
            for k in (2, 3, 4)]
    assert mses[0] > mses[1] > mses[2] >= 0


def test_pca_viz_dims_3(client):
    d = data_of(post(client, "/api/reduce/pca", dataset="iris", n_components=3, viz_dims=3, sample_size=60))
    assert d["points"].get("z") is not None and len(d["points"]["z"]) == 60


@pytest.mark.parametrize("body, field", [
    ({"n_components": 9}, "n_components"),                      # > n_features (4)
    ({"n_components": 1, "viz_dims": 2}, "n_components"),       # can't draw 2D from 1 component
    ({"n_components": 0}, "n_components"),
    ({"n_components": "abc"}, "n_components"),
    ({"sample_size": 1}, "sample_size"),
    ({"scaling": "bogus"}, "scaling"),
])
def test_pca_rejects_bad_input_with_field(client, body, field):
    r = post(client, "/api/reduce/pca", dataset="iris", **body)
    assert r.status_code == 422, r.get_json()
    err = r.get_json()["error"]
    assert err["field"] == field and err["message"]


def test_unknown_dataset_is_rejected(client):
    assert post(client, "/api/reduce/pca", dataset="nope").status_code in (404, 422)


def test_identical_requests_are_cached_and_equal(client):
    a = post(client, "/api/reduce/pca", dataset="wine", n_components=3, sample_size=100, seed=7).get_json()
    b = post(client, "/api/reduce/pca", dataset="wine", n_components=3, sample_size=100, seed=7).get_json()
    assert b["metadata"]["cache_hit"] is True
    assert a["data"]["points"] == b["data"]["points"]


# ------------------------------------------------------------------------ t-SNE
def test_tsne_small_run_and_not_applicable_metrics(client):
    d = data_of(post(client, "/api/reduce/tsne", dataset="iris", sample_size=90, perplexity=10, max_iter=MIN_TSNE_ITER, seed=3))
    assert len(d["points"]["x"]) == 90
    m = d["metrics"]
    assert m["kl_divergence"] is not None and np.isfinite(m["kl_divergence"]) and m["kl_divergence"] > 0
    assert 0.5 < m["trustworthiness"] <= 1.0
    # t-SNE is non-parametric: these must be absent, never faked
    for key in ("explained_variance", "reconstruction_mse", "classification_accuracy"):
        assert key not in m, key
        assert key in d["not_applicable"], key
    assert d["params"]["max_iter"] == MIN_TSNE_ITER


def test_tsne_is_reproducible_for_a_fixed_seed(client):
    kw = dict(dataset="iris", sample_size=60, perplexity=8, max_iter=MIN_TSNE_ITER, seed=11)
    a = data_of(post(client, "/api/reduce/tsne", **kw))
    client.application.extensions["dimenlab"].cache.clear()          # force a real second computation
    b = data_of(post(client, "/api/reduce/tsne", **kw))
    np.testing.assert_allclose(a["points"]["x"], b["points"]["x"], rtol=1e-4, atol=1e-4)


def test_tsne_minimum_iterations_regression(client):
    """scikit-learn skips the optimisation phase at <=250 iterations and reports KL = 1.797e308.
    DimenLab must refuse such runs instead of showing that sentinel as a metric."""
    r = post(client, "/api/reduce/tsne", dataset="iris", sample_size=60, perplexity=8, max_iter=250)
    assert r.status_code == 422 and r.get_json()["error"]["field"] == "max_iter"


def test_tsne_perplexity_must_be_below_sample_count(client):
    r = post(client, "/api/reduce/tsne", dataset="iris", sample_size=30, perplexity=500)
    assert r.status_code == 422
    assert r.get_json()["error"]["code"] == "invalid_perplexity"


def test_tsne_does_not_use_removed_sklearn_argument():
    import inspect
    from sklearn.manifold import TSNE
    params = inspect.signature(TSNE.__init__).parameters
    assert "max_iter" in params and "n_iter" not in params


# --------------------------------------------------------------------- comparison
def test_comparison_pca_vs_tsne_reports_each_methods_own_metrics(client):
    d = data_of(post(client, "/api/compare", dataset="iris", sample_size=90, methods=["pca", "tsne"], perplexity=10, tsne_iter=MIN_TSNE_ITER, seed=2))
    pca, tsne = d["methods"]["pca"], d["methods"]["tsne"]
    assert pca["metrics"]["explained_variance"] is not None and pca["metrics"]["reconstruction_mse"] is not None
    assert tsne["metrics"]["explained_variance"] is None and tsne["metrics"]["reconstruction_mse"] is None   # N/A, never invented
    assert tsne["metrics"]["kl_divergence"] is not None and pca["metrics"]["kl_divergence"] is None
    for m in (pca, tsne):
        assert -1 <= m["metrics"]["silhouette_labels"] <= 1 and 0 <= m["metrics"]["trustworthiness"] <= 1
        assert m["runtime_seconds"] >= 0 and len(m["coords"]["x"]) == 90
    assert d["method_order"] == ["pca", "tsne"]


def test_comparison_needs_at_least_one_method(client):
    assert post(client, "/api/compare", dataset="iris", methods=[]).status_code == 422
    assert post(client, "/api/compare", dataset="iris", methods=["pca", "bogus"]).status_code == 422


# ------------------------------------------------------------- SVD solver honesty
def _wide_csv():
    rng = np.random.default_rng(0)
    latent = rng.normal(size=(600, 12)) @ rng.normal(size=(12, 100))
    import pandas as pd
    return pd.DataFrame(latent + rng.normal(scale=0.5, size=latent.shape), columns=[f"f{i}" for i in range(100)])


def test_pca_reports_the_solver_that_actually_ran_and_flags_the_approximate_one(client):
    """'auto' resolves inside scikit-learn. A few components of a 600 x 100 matrix get the randomized (approximate) solver;
    the response must say so instead of echoing 'auto', and exact solvers must not carry that caveat."""
    from tests.conftest import csv_bytes, upload
    raw = csv_bytes(_wide_csv())

    def fit(**extra):
        r = upload(client, "/api/reduce/pca", raw, {"dataset": "custom", "n_components": 5, "sample_size": 600, "seed": 1, "scaling": "none", **extra})
        assert r.status_code == 200, r.get_json()
        return r.get_json()["data"]

    approx, exact = fit(), fit(svd_solver="full")
    assert approx["params"]["svd_solver_requested"] == "auto" and approx["params"]["svd_solver_used"] == "randomized"
    assert any("randomized" in n.lower() and "approximation" in n.lower() for n in approx["notes"])
    assert exact["params"]["svd_solver_used"] == "full"
    assert not any("approximation" in n.lower() for n in exact["notes"])
    # an approximation cannot beat the exact optimum beyond float32 rounding (data are float32, so ~1e-7)
    assert exact["metrics"]["total_explained_variance"] >= approx["metrics"]["total_explained_variance"] - 1e-5
    assert exact["metrics"]["reconstruction_mse"] <= approx["metrics"]["reconstruction_mse"] * (1 + 1e-5)


def test_small_inputs_use_an_exact_solver_without_the_caveat(client):
    d = data_of(post(client, "/api/reduce/pca", dataset="iris", n_components=3, sample_size=150, seed=1))
    assert d["params"]["svd_solver_used"] in {"full", "covariance_eigh"}
    assert not any("approximation" in n.lower() for n in d["notes"])
