"""Custom CSV upload: validation, privacy (nothing stored), and formula-injection-safe exports."""
from __future__ import annotations

import io
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tests.conftest import csv_bytes, make_app, upload

COLS = ["f0", "f1", "f2", "f3", "f4"]


def err(resp):
    return resp.get_json()["error"]


# ---------------------------------------------------------------------- preview
def test_preview_reports_columns_and_limits(client, blobs_df):
    r = upload(client, "/api/upload/preview", csv_bytes(blobs_df))
    assert r.status_code == 200
    d = r.get_json()["data"]
    assert d["rows"] == 60 and d["columns"] == 7
    assert set(COLS) <= set(d["numeric_columns"]) and "group" not in d["numeric_columns"]
    assert {c["name"] for c in d["column_info"]} == set(blobs_df.columns)
    assert d["limits"]["max_rows"] > 0 and "not stored" in d["privacy_notice"]
    assert len(d["preview"]) <= 20


def test_preview_warns_about_missing_constant_and_infinite(client):
    df = pd.DataFrame({"a": [1, 2, np.nan, 4, 5, 6], "b": [1.0] * 6, "c": [1, 2, np.inf, 4, 5, 7], "d": [3, 1, 4, 1, 5, 9]})
    warnings = " ".join(upload(client, "/api/upload/preview", csv_bytes(df)).get_json()["warnings"])
    assert "missing" in warnings and "constant" in warnings and "infinite" in warnings


# ------------------------------------------------------------------- rejections
@pytest.mark.parametrize("raw, name, status, code", [
    (b"a,b\n1,2\n3,4\n", "data.txt", 415, "unsupported_file_type"),
    (b"a,b\n1,2\n3,4\n", "data.csv.exe", 415, "unsupported_file_type"),
    (b"", "data.csv", 422, "empty_file"),
    (b"   \n\n", "data.csv", 422, "empty_file"),
    (b"a,b,c\n", "data.csv", 422, "empty_dataset"),
    (b"MZ\x90\x00\x03\x00\x00\x00" + b"x" * 200, "data.csv", 415, "binary_file_rejected"),                  # Windows executable
    (b"\x80\x04\x95\x10\x00\x00\x00\x00\x00\x00\x00}\x94." + b"x" * 50, "data.csv", 415, "binary_file_rejected"),  # pickle
    (b"PK\x03\x04" + b"x" * 200, "data.csv", 415, "binary_file_rejected"),                                    # zip / xlsx
    (b"\x7fELF" + b"x" * 200, "data.csv", 415, "binary_file_rejected"),                                       # ELF
    (b"a,b\n1,2\n\xff\xfe\xfd,4\n", "data.csv", 422, "invalid_encoding"),
    (b'a,b\n1,2\n3,4,5,6\n', "data.csv", 422, "malformed_csv"),
])
def test_rejected_files(client, raw, name, status, code):
    r = upload(client, "/api/upload/preview", raw, filename=name)
    assert r.status_code == status, r.get_json()
    assert err(r)["code"] == code
    assert "Traceback" not in r.get_data(as_text=True)


def test_missing_file_part(client):
    r = client.post("/api/upload/preview", data={}, content_type="multipart/form-data")
    assert r.status_code == 422 and err(r)["code"] == "missing_file"


def test_preview_requires_multipart(client):
    assert client.post("/api/upload/preview", json={"a": 1}).status_code == 415


def test_limits_are_enforced():
    app = make_app(max_upload_bytes=2048, max_upload_rows=15)
    c = app.test_client()
    big = ("a,b\n" + "1,2\n" * 1000).encode()                                   # > 2 KB
    assert upload(c, "/api/upload/preview", big).status_code == 413
    assert err(upload(c, "/api/upload/preview", big))["code"] == "file_too_large"
    many_rows = ("a,b\n" + "1,2\n" * 40).encode()                                # < 2 KB, > 15 rows
    r = upload(c, "/api/upload/preview", many_rows)
    assert r.status_code == 413 and err(r)["code"] == "too_many_rows"


def test_too_many_feature_columns_rejected():
    app = make_app(max_upload_features=5)
    c = app.test_client()
    df = pd.DataFrame(np.random.default_rng(0).normal(size=(10, 80)), columns=[f"c{i}" for i in range(80)])
    r = upload(c, "/api/upload/preview", csv_bytes(df))
    assert r.status_code == 413 and err(r)["code"] == "too_many_columns"


# ------------------------------------------------------------------ custom runs
def run(client, algo, blobs_df, **params):
    body = {"dataset": "custom", "label_column": "group", "id_column": "sample_id", **params}
    return upload(client, f"/api/reduce/{algo}", csv_bytes(blobs_df), body)


def test_custom_pca_run_uses_label_and_id_columns(client, blobs_df):
    r = run(client, "pca", blobs_df, n_components=3, sample_size=60)
    d = r.get_json()["data"]
    assert r.status_code == 200, r.get_json()
    assert sorted(d["label_names"]) == ["a", "b", "c"]
    assert d["points"]["ids"][0] == "s0" and len(d["points"]["x"]) == 60
    assert d["dimensions"]["original"] == 5                      # label/id columns are not features
    assert r.get_json()["metadata"]["custom_dataset"] is True


def test_custom_runs_are_never_cached(client, blobs_df):
    run(client, "pca", blobs_df, n_components=3, sample_size=60)
    second = run(client, "pca", blobs_df, n_components=3, sample_size=60).get_json()
    assert second["metadata"]["cache_hit"] is False


def test_custom_tsne_run_separates_blobs(client, blobs_df):
    r = run(client, "tsne", blobs_df, sample_size=60, perplexity=10, max_iter=300)
    assert r.status_code == 200, r.get_json()
    assert r.get_json()["data"]["metrics"]["trustworthiness"] > 0.9


@pytest.mark.parametrize("params, field", [
    ({"label_column": "missing"}, "label_column"),
    ({"id_column": "missing"}, "id_column"),
    ({"label_column": "group", "id_column": "group"}, "label_column"),
    ({"feature_columns": ["f0", "nope"]}, "feature_columns"),
    ({"feature_columns": ["f0"]}, "feature_columns"),                         # < 2 features
    ({"feature_columns": ["f0", "group"]}, "feature_columns"),                # text column forced in
    ({"feature_columns": "f0"}, "feature_columns"),
])
def test_custom_column_selection_errors(client, blobs_df, params, field):
    body = {"dataset": "custom", **params}
    r = upload(client, "/api/reduce/pca", csv_bytes(blobs_df), body)
    assert r.status_code == 422, r.get_json()
    assert err(r)["field"] == field


def test_custom_without_file_is_rejected(client):
    r = client.post("/api/reduce/pca", json={"dataset": "custom"})
    assert r.status_code == 422 and err(r)["code"] == "missing_file"


def test_only_non_numeric_columns(client):
    df = pd.DataFrame({"name": list("abcdef"), "city": list("uvwxyz")})
    r = upload(client, "/api/reduce/pca", csv_bytes(df), {"dataset": "custom"})
    assert r.status_code == 422 and err(r)["code"] == "too_few_features"


# ---------------------------------------------------------------------- privacy
def _snapshot(root: Path) -> set[str]:
    return {str(p) for p in root.rglob("*") if p.is_file() and "__pycache__" not in p.parts and ".venv" not in p.parts}


def test_upload_writes_nothing_to_disk_and_is_not_logged(client, blobs_df, tmp_path, monkeypatch, caplog):
    secret = "ultra-secret-marker-9137"
    blobs_df = blobs_df.copy()
    blobs_df["group"] = secret
    root = Path(__file__).resolve().parent.parent
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    before_project, before_tmp = _snapshot(root), _snapshot(tmp_path)
    with caplog.at_level("DEBUG"):
        upload(client, "/api/upload/preview", csv_bytes(blobs_df))
        run(client, "pca", blobs_df, n_components=3, sample_size=60, label_column=None)
    assert _snapshot(root) == before_project, "upload created files inside the project"
    assert _snapshot(tmp_path) == before_tmp, "upload created temp files"
    assert secret not in caplog.text


# ---------------------------------------------------------- formula injection
EVIL = ["=cmd|' /C calc'!A0", "@SUM(1+1)", "+evil", "-2+3", "\tTAB", "\rCR"]


def test_exported_csv_neutralises_formula_injection(client):
    rng = np.random.default_rng(0)
    n = len(EVIL) * 4
    df = pd.DataFrame(rng.normal(size=(n, 4)), columns=list("wxyz"))
    df["label"] = [EVIL[i % len(EVIL)] for i in range(n)]
    df["rid"] = [EVIL[i % len(EVIL)] + str(i) for i in range(n)]
    r = upload(client, "/api/reduce/pca", csv_bytes(df), {"dataset": "custom", "label_column": "label", "id_column": "rid", "n_components": 2, "sample_size": n})
    assert r.status_code == 200, r.get_json()
    result = r.get_json()["data"]
    out = client.post("/api/export/embedding_csv", json={"result": result})
    assert out.status_code == 200 and out.mimetype == "text/csv"
    import csv
    rows = list(csv.reader(io.StringIO(out.get_data(as_text=True))))
    header, body = rows[0], rows[1:]
    assert len(body) == n
    text_cells = [c for row in body for c in row[:3]]                              # row_id, label, label_name
    assert all(not c.startswith(("=", "+", "-", "@", "\t", "\r")) for c in text_cells), [c for c in text_cells if c[:1] in "=+-@\t\r"][:3]
    assert any(c.startswith("'=") for c in text_cells)                               # neutralised, not dropped
    assert header[0] == "row_id"
