"""Shared fixtures.

Tests run on deterministic, tiny data (scikit-learn's bundled Iris/Digits/Wine and seeded random arrays), so they
never need the Fashion-MNIST download. The few tests that exercise the bundled Fashion sample skip themselves
when ``data/samples/fashion_mnist_sample.npz`` is absent.
"""
from __future__ import annotations

import io
import os
import sys
from pathlib import Path

# Make developer environment variables irrelevant to the test run.
for _name in [k for k in os.environ if k.startswith("DIMENLAB_")]:
    del os.environ[_name]

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from app import create_app  # noqa: E402
from config import Config  # noqa: E402


def make_app(**overrides):
    base = dict(rate_limit_per_minute=100_000, light_rate_limit_per_minute=100_000, log_level="WARNING")
    base.update(overrides)
    return create_app(Config.from_env(**base))


@pytest.fixture(scope="session")
def app():
    return make_app()


@pytest.fixture()
def client(app):
    return app.test_client()


@pytest.fixture(scope="session")
def fashion_available(app) -> bool:
    return Path(app.extensions["dimenlab"].cfg.fashion_sample_path).exists()


@pytest.fixture()
def requires_fashion(fashion_available):
    if not fashion_available:
        pytest.skip("bundled Fashion-MNIST sample not present (run scripts/prepare_data.py)")


def csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


@pytest.fixture()
def blobs_df() -> pd.DataFrame:
    """60 rows, 3 well separated Gaussian blobs in 5 numeric dims, plus id and label columns."""
    rng = np.random.default_rng(0)
    centers = np.array([[0, 0, 0, 0, 0], [6, 6, 0, 0, 0], [0, 0, 8, 8, 0]], dtype=float)
    X = np.vstack([c + rng.normal(size=(20, 5)) for c in centers])
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(5)])
    df.insert(0, "sample_id", [f"s{i}" for i in range(len(df))])
    df["group"] = np.repeat(["a", "b", "c"], 20)
    return df


def upload(client, path: str, raw: bytes, params: dict | None = None, filename: str = "data.csv"):
    import json
    data = {"file": (io.BytesIO(raw), filename)}
    if params is not None:
        data["params"] = json.dumps(params)
    return client.post(path, data=data, content_type="multipart/form-data")
