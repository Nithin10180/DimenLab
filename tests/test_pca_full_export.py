"""Tests for full-component PCA CSV streaming exports (e.g. all 120 PCs, not just 2D/3D)."""
from __future__ import annotations

import csv
import io
import json

import numpy as np
import pandas as pd
import pytest

from tests.conftest import csv_bytes, make_app, upload


def _parse_csv(resp) -> list[list[str]]:
    return list(csv.reader(io.StringIO(resp.get_data(as_text=True))))


def test_fashion_pca_full_csv_exports_all_120_components(client, requires_fashion):
    r = client.post("/api/export/pca_full_csv", json={
        "dataset": "fashion_mnist",
        "n_components": 120,
        "sample_size": 200,
        "seed": 42,
        "scaling": "none",
        "viz_dims": 2,
        "variance_targets": True,
    })
    assert r.status_code == 200, r.get_data(as_text=True)[:300]
    assert r.mimetype == "text/csv"
    assert r.headers["Cache-Control"] == "no-store"
    assert r.headers["X-Content-Type-Options"] == "nosniff"
    rows = _parse_csv(r)
    header, body = rows[0], rows[1:]
    assert header[:3] == ["row_id", "label", "label_name"]
    assert header[3:] == [f"PC{i}" for i in range(1, 121)]
    assert len(body) == 200
    assert all(len(row) == 123 for row in body)
    assert body[0][0].startswith("train-")
    # Confirm coordinates match live PCA API first 2 components
    live = client.post("/api/reduce/pca", json={
        "dataset": "fashion_mnist", "n_components": 120, "sample_size": 200,
        "seed": 42, "scaling": "none", "viz_dims": 2, "variance_targets": True,
    }).get_json()["data"]
    assert float(body[0][3]) == pytest.approx(live["points"]["x"][0], abs=1e-3)
    assert float(body[0][4]) == pytest.approx(live["points"]["y"][0], abs=1e-3)


def test_custom_csv_full_pca_export_preserves_ids_and_escapes_formulas(client):
    rng = np.random.default_rng(1)
    n = 30
    df = pd.DataFrame(rng.normal(size=(n, 10)), columns=[f"f{i}" for i in range(10)])
    df["rid"] = [f"=id{i}" if i == 0 else f"r{i}" for i in range(n)]
    df["lab"] = ["+grp" if i % 2 == 0 else "ok" for i in range(n)]
    r = upload(client, "/api/export/pca_full_csv", csv_bytes(df), {
        "dataset": "custom", "id_column": "rid", "label_column": "lab",
        "n_components": 8, "sample_size": n, "viz_dims": 2, "scaling": "standard",
    })
    assert r.status_code == 200, r.get_data(as_text=True)[:300]
    rows = _parse_csv(r)
    assert rows[0] == ["row_id", "label", "label_name"] + [f"PC{i}" for i in range(1, 9)]
    assert len(rows) == n + 1
    assert rows[1][0] == "'=id0"
    assert rows[1][2] == "'+grp"


def test_pca_full_csv_enforces_cell_cap():
    c = make_app(max_pca_export_cells=500).test_client()
    r = c.post("/api/export/pca_full_csv", json={"dataset": "digits", "n_components": 30, "sample_size": 100})
    assert r.status_code == 422
    assert r.get_json()["error"]["code"] == "export_too_large"
