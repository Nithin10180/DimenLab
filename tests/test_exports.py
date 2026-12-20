"""Export endpoints and the printable report."""
from __future__ import annotations

import csv
import io
import json
from html.parser import HTMLParser

import pytest

from services import exports
from utils.serialization import build_csv, safe_csv_cell, safe_filename


@pytest.fixture(scope="module")
def pca_result(app):
    c = app.test_client()
    return c.post("/api/reduce/pca", json={"dataset": "iris", "n_components": 3, "sample_size": 90, "seed": 5}).get_json()["data"]


@pytest.fixture(scope="module")
def tsne_result(app):
    c = app.test_client()
    return c.post("/api/reduce/tsne", json={"dataset": "iris", "sample_size": 60, "perplexity": 8, "max_iter": 300, "seed": 5}).get_json()["data"]


@pytest.fixture(scope="module")
def compare_result(app):
    c = app.test_client()
    return c.post("/api/compare", json={"dataset": "iris", "sample_size": 60, "perplexity": 8, "tsne_iter": 300, "seed": 5}).get_json()["data"]


class _Elements(HTMLParser):
    """Collect every start tag with its attribute names, and the attributes of <script> tags."""

    def __init__(self):
        super().__init__()
        self.seen: list[tuple[str, list[str]]] = []
        self.scripts: list[dict] = []

    def handle_starttag(self, tag, attrs):
        self.seen.append((tag, [k for k, _ in attrs]))
        if tag == "script":
            self.scripts.append({"src": dict(attrs).get("src") or ""})


def _export(client, kind, result):
    return client.post(f"/api/export/{kind}", json={"result": result})


def _rows(resp):
    return list(csv.reader(io.StringIO(resp.get_data(as_text=True))))


# ------------------------------------------------------------------ helpers
@pytest.mark.parametrize("value, expected", [
    ("=1+1", "'=1+1"), ("+cmd", "'+cmd"), ("@x", "'@x"), ("-x", "'-x"), ("\tx", "'\tx"), ("\rx", "'\rx"),
    ("-1", "-1"), ("-2e-3", "-2e-3"), ("-3.5", "-3.5"),             # negative numbers stored as text (e.g. label "-1") stay intact
    ("+3.5", "'+3.5"),                                              # a leading "+" is escaped even before digits (conservative)
    ("hello", "hello"), ("", ""), (None, None), (3, 3), (1.5, "1.5"),
])
def test_safe_csv_cell(value, expected):
    assert safe_csv_cell(value) == expected


def test_build_csv_escapes_headers_too_and_quotes_commas():
    out = build_csv(["=bad", "ok"], [["a,b", 'say "hi"']])
    assert out.splitlines()[0] == "'=bad,ok"
    assert list(csv.reader(io.StringIO(out)))[1] == ["a,b", 'say "hi"']


@pytest.mark.parametrize("raw", ["../../etc/passwd", 'a"b\r\nSet-Cookie: x=1', "x" * 500, "", "   "])
def test_safe_filename_is_conservative(raw):
    name = safe_filename(raw)
    assert name and len(name) <= 80 and all(ch.isalnum() or ch in "._-" for ch in name) and not name.startswith(".")


# ---------------------------------------------------------------- endpoints
def test_embedding_csv(client, pca_result):
    r = _export(client, "embedding_csv", pca_result)
    assert r.status_code == 200 and r.mimetype == "text/csv"
    assert 'filename="dimenlab_pca_iris_embedding.csv"' in r.headers["Content-Disposition"]
    assert r.headers["Cache-Control"] == "no-store" and r.headers["X-Content-Type-Options"] == "nosniff"
    rows = _rows(r)
    assert rows[0] == ["row_id", "label", "label_name", "PC1", "PC2"]            # viz_dims defaults to 2
    assert len(rows) == 91 and all(len(row) == len(rows[0]) for row in rows)
    float(rows[1][-1])                                                      # coordinates are numbers


def test_variance_csv_is_pca_only(client, pca_result, tsne_result):
    r = _export(client, "variance_csv", pca_result)
    rows = _rows(r)
    assert rows[0] == ["component", "eigenvalue", "explained_variance_ratio", "cumulative_explained_variance"]
    assert [row[0] for row in rows[1:]] == ["1", "2", "3"]
    assert float(rows[-1][3]) == pytest.approx(pca_result["variance"]["cumulative"][2], abs=1e-6)
    bad = _export(client, "variance_csv", tsne_result)
    assert bad.status_code == 422 and bad.get_json()["error"]["code"] == "not_applicable"


def test_config_json_has_seed_params_and_no_points(client, pca_result):
    r = _export(client, "config_json", pca_result)
    cfg = json.loads(r.get_data(as_text=True))
    assert r.mimetype == "application/json" and cfg["app"] == "DimenLab" and cfg["algorithm"] == "pca"
    assert cfg["random_seed"] == 5 and cfg["parameters"]["n_components"] == 3
    assert "points" not in cfg and cfg["dataset"]["id"] == "iris"


def test_metrics_exports_do_not_invent_values_for_tsne(client, tsne_result):
    rows = _rows(_export(client, "metrics_csv", tsne_result))
    assert rows[0] == ["method", "metric", "value"]
    metric_names = {row[1] for row in rows[1:]}
    assert {"kl_divergence", "trustworthiness"} <= metric_names
    assert not metric_names & {"explained_variance", "reconstruction_mse", "classification_accuracy"}
    j = json.loads(_export(client, "metrics_json", tsne_result).get_data(as_text=True))["evaluation"]
    assert not {"explained_variance", "reconstruction_mse", "classification_accuracy"} & set(j["metrics"])
    assert {"explained_variance", "reconstruction_mse", "classification_accuracy"} <= set(j["not_applicable"])


def test_comparison_exports(client, compare_result):
    rows = _rows(_export(client, "embedding_csv", compare_result))
    assert rows[0][0] == "row_id" and {"PC1", "PC2"} <= set(rows[0]) and any(h.lower().startswith(("tsne", "t-sne")) for h in rows[0])
    metrics = _rows(_export(client, "metrics_csv", compare_result))
    methods = {row[0] for row in metrics[1:]}
    assert methods >= {"pca", "tsne"}
    na = [row for row in metrics[1:] if row[0] == "tsne" and row[1] in ("explained_variance", "reconstruction_mse")]
    assert all(row[2] == "N/A" for row in na)


@pytest.mark.parametrize("kind", ["embedding_csv", "variance_csv", "config_json", "metrics_json", "metrics_csv"])
@pytest.mark.parametrize("payload", [None, [], "text", 42])
def test_non_object_export_payloads_are_client_errors(client, kind, payload):
    r = client.post(f"/api/export/{kind}", json={"result": payload})
    assert 400 <= r.status_code < 500, (kind, payload, r.status_code)
    assert "Traceback" not in r.get_data(as_text=True)


@pytest.mark.parametrize("kind", ["embedding_csv", "variance_csv"])
@pytest.mark.parametrize("payload", [{"algorithm": "pca"}, {"algorithm": "pca", "points": {"ids": "x"}}, {"algorithm": "nope", "points": {}}])
def test_point_exports_need_real_point_data(client, kind, payload):
    r = client.post(f"/api/export/{kind}", json={"result": payload})
    assert 400 <= r.status_code < 500


@pytest.mark.parametrize("kind", ["config_json", "metrics_json", "metrics_csv"])
def test_metadata_exports_of_sparse_payload_never_crash(client, kind):
    r = client.post(f"/api/export/{kind}", json={"result": {"algorithm": "pca", "points": {"ids": "x"}}})
    assert r.status_code < 500 and "Traceback" not in r.get_data(as_text=True)


def test_unknown_export_kind(client):
    r = client.post("/api/export/exe", json={"result": {}})
    assert r.status_code == 404 and r.get_json()["error"]["code"] == "unknown_export"


def test_export_rejects_oversized_point_lists(client, pca_result):
    big = json.loads(json.dumps(pca_result))
    n = exports.MAX_EXPORT_ROWS + 1
    big["points"] = {"ids": [str(i) for i in range(n)], "x": [0.0] * n, "y": [0.0] * n, "labels": [0] * n}
    assert _export(client, "embedding_csv", big).status_code == 422


# ----------------------------------------------------------------- report
def test_report_renders_and_escapes_untrusted_strings(client, pca_result):
    evil = json.loads(json.dumps(pca_result))
    evil["dataset"]["name"] = "<script>alert(1)</script><img src=x onerror=alert(2)>"
    evil["params"]["note"] = '"><svg onload=alert(3)>'
    evil["notes"] = ["<b>bold</b> <script>alert(4)</script>"]
    r = client.post("/api/export/report", data={"payload": json.dumps(evil)})
    html = r.get_data(as_text=True)
    assert r.status_code == 200 and r.mimetype == "text/html" and r.headers["Cache-Control"] == "no-store"
    assert "<script>alert" not in html and "<img src=x" not in html and "<svg onload" not in html and "<b>bold</b>" not in html
    assert "&lt;script&gt;alert(1)" in html
    assert "Content-Security-Policy" in r.headers
    parser = _Elements()
    parser.feed(html)
    assert not [a for tag, attrs in parser.seen for a in attrs if a.startswith("on")], "event-handler attribute in report"
    assert not [t for t, _ in parser.seen if t in {"img", "svg", "iframe", "object", "embed"}], "unexpected element injected"
    assert all(a["src"].startswith("/static/") for a in parser.scripts), "only same-origin scripts"


def test_report_has_provenance_and_na_for_tsne(client, tsne_result):
    html = client.post("/api/export/report", data={"payload": json.dumps(tsne_result)}).get_data(as_text=True)
    assert "DimenLab" in html and "t-sne" in html.lower()
    assert "reconstruction_mse" not in html or "not applicable" in html.lower() or "n/a" in html.lower()


def test_report_rejects_bad_payload(client):
    assert client.post("/api/export/report", data={"payload": "{not json"}).status_code == 400
    assert 400 <= client.post("/api/export/report", data={"payload": json.dumps({"x": 1})}).status_code < 500
