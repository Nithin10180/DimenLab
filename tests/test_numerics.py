"""Numerical correctness of the PCA machinery, metrics and preprocessing (no web layer)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.decomposition import PCA

from services.datasets import Dataset
from services.metrics import feature_reduction_pct, reconstruction_mse, silhouette_by_labels, trustworthiness_score
from services.preprocessing import PreprocessConfig, preprocess
from services.reconstruction import FittedPCA
from utils.errors import ValidationError


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(1)
    mix = rng.normal(size=(12, 12))
    return (rng.normal(size=(200, 12)) @ mix).astype(np.float32)


# ------------------------------------------------------------------ FittedPCA
def test_fitted_pca_matches_sklearn_transform_and_inverse(data):
    pca = PCA(n_components=8, svd_solver="full", random_state=0).fit(data)
    fp = FittedPCA.from_sklearn(pca)
    np.testing.assert_allclose(fp.transform(data, 8), pca.transform(data), rtol=1e-3, atol=1e-3)
    Z = pca.transform(data)
    np.testing.assert_allclose(fp.inverse_transform(Z, 8), pca.inverse_transform(Z), rtol=1e-3, atol=1e-3)


def test_prefix_of_one_model_equals_a_smaller_model(data):
    """The reconstruction lab relies on this: first k components of a big fit == the k-component projection."""
    fp = FittedPCA.from_sklearn(PCA(n_components=10, svd_solver="full").fit(data))
    np.testing.assert_allclose(fp.transform(data, 3), fp.transform(data, 10)[:, :3], rtol=1e-5, atol=1e-5)
    small = FittedPCA.from_sklearn(PCA(n_components=3, svd_solver="full").fit(data))
    r_big, r_small = fp.reconstruct(data, 3), small.reconstruct(data, 3)
    assert abs(reconstruction_mse(data, r_big) - reconstruction_mse(data, r_small)) < 1e-3 * reconstruction_mse(data, r_small)


def test_reconstruction_error_decreases_with_k_and_reaches_zero(data):
    fp = FittedPCA.from_sklearn(PCA(n_components=12, svd_solver="full").fit(data))
    errs = [reconstruction_mse(data, fp.reconstruct(data, k)) for k in range(1, 13)]
    assert all(a >= b - 1e-9 for a, b in zip(errs, errs[1:]))
    assert errs[-1] < 1e-6


def test_in_sample_mse_equals_discarded_eigenvalues(data):
    """MSE * p * n / (n - 1) == sum of discarded eigenvalues (the identity the Learn page states)."""
    k = 4
    pca = PCA(n_components=12, svd_solver="full").fit(data)
    fp = FittedPCA.from_sklearn(pca)
    n, p = data.shape
    mse = reconstruction_mse(data, fp.reconstruct(data, k))
    discarded = pca.explained_variance_[k:].sum()
    assert mse * p * n / (n - 1) == pytest.approx(discarded, rel=1e-3)


def test_mse_never_clips():
    x = np.zeros((1, 4))
    x_hat = np.array([[2.0, -3.0, 0.5, 0.0]])           # outside [0, 1]: must count in full
    assert reconstruction_mse(x, x_hat) == pytest.approx((4 + 9 + 0.25) / 4)


def test_feature_reduction_formula():
    assert feature_reduction_pct(784, 120) == pytest.approx(84.6939, abs=1e-3)
    assert feature_reduction_pct(10, 10) == 0.0


# --------------------------------------------------------------------- metrics
def test_trustworthiness_in_range_and_clamped():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 6))
    score, k = trustworthiness_score(X, X[:, :2], n_neighbors=5)
    assert 0.0 <= score <= 1.0 and k == 5
    score, k = trustworthiness_score(X[:8], X[:8, :2], n_neighbors=50)   # k must be < n/2
    assert k == 3 and 0.0 <= score <= 1.0
    assert trustworthiness_score(X, X, n_neighbors=5)[0] == pytest.approx(1.0)


def test_silhouette_needs_labels_and_two_classes():
    rng = np.random.default_rng(0)
    Z = np.vstack([rng.normal(0, 0.1, (15, 2)), rng.normal(5, 0.1, (15, 2))])
    y = np.array([0] * 15 + [1] * 15)
    assert silhouette_by_labels(Z, y) > 0.9
    assert silhouette_by_labels(Z, None) is None
    assert silhouette_by_labels(Z, np.zeros(30, int)) is None


# --------------------------------------------------------------- preprocessing
def _ds(X, y=None, ids=None, names=None):
    X = np.asarray(X, dtype=np.float32)
    return Dataset(id="t", name="t", description="", X=X, y=y, row_ids=np.array(ids if ids is not None else [f"r{i}" for i in range(len(X))]),
                   feature_names=names or [f"f{i}" for i in range(X.shape[1])], is_custom=True)


def test_median_imputation_and_input_not_mutated():
    X = np.array([[1, 10, 5], [2, np.nan, 5.5], [3, 30, 6], [4, 40, 7]], dtype=np.float32)
    before = X.copy()
    res = preprocess(_ds(X), PreprocessConfig(scaling="none"))
    np.testing.assert_array_equal(np.isnan(X), np.isnan(before))          # caller's array untouched
    assert res.X[1, 1] == pytest.approx(30.0)                             # median of [10, 30, 40]
    assert np.isfinite(res.X).all()


def test_infinities_are_treated_as_missing():
    X = np.array([[1, 1.0], [2, np.inf], [3, 3.0], [4, 5.0]], dtype=np.float32)
    res = preprocess(_ds(X), PreprocessConfig())
    assert np.isfinite(res.X).all() and any("infinite" in n for n in res.info["notes"])


def test_constant_and_all_missing_columns_removed():
    X = np.column_stack([np.arange(6), np.full(6, 7.0), np.full(6, np.nan), np.arange(6)[::-1] * 2.0]).astype(np.float32)
    res = preprocess(_ds(X, names=["a", "const", "empty", "b"]), PreprocessConfig())
    assert res.feature_names == ["a", "b"]
    reasons = {r["feature"]: r["reason"] for r in res.info["removed_features"]}
    assert reasons == {"const": "constant value", "empty": "all values missing"}


def test_too_few_features_after_cleaning_is_a_validation_error():
    X = np.column_stack([np.arange(6), np.full(6, 1.0)]).astype(np.float32)
    with pytest.raises(ValidationError):
        preprocess(_ds(X), PreprocessConfig())


@pytest.mark.parametrize("mode", ["standard", "minmax", "none"])
def test_scaling_modes(mode):
    rng = np.random.default_rng(0)
    X = (rng.normal(size=(50, 3)) * [1, 100, 1000] + [0, 50, -20]).astype(np.float32)
    res = preprocess(_ds(X), PreprocessConfig(scaling=mode))
    if mode == "standard":
        np.testing.assert_allclose(res.X.mean(axis=0), 0, atol=1e-4)
        np.testing.assert_allclose(res.X.std(axis=0), 1, atol=1e-3)
    elif mode == "minmax":
        assert res.X.min() >= -1e-6 and res.X.max() <= 1 + 1e-6
    else:
        np.testing.assert_array_equal(res.X, X)
    np.testing.assert_allclose(res.reverse_scaling(res.X), X, rtol=1e-3, atol=1e-3)   # original units recoverable


def test_duplicates_dropped_keep_first_and_ids_follow():
    X = np.array([[1, 2], [3, 4], [1, 2], [5, 6], [3, 4]], dtype=np.float32)
    res = preprocess(_ds(X, y=np.array([0, 1, 0, 2, 1]), ids=list("abcde")), PreprocessConfig(drop_duplicates=True))
    assert list(res.row_ids) == ["a", "b", "d"] and list(res.labels) == [0, 1, 2]


def test_preprocessing_is_deterministic():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(30, 4)).astype(np.float32)
    X[3, 1] = np.nan
    a = preprocess(_ds(X), PreprocessConfig(scaling="standard")).X
    b = preprocess(_ds(X), PreprocessConfig(scaling="standard")).X
    np.testing.assert_array_equal(a, b)
