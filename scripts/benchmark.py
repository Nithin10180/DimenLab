"""Measure DimenLab's own services on this machine and write the results to ``benchmarks/``.

Everything reported is MEASURED by this script; nothing is estimated or copied from elsewhere.

How it measures
---------------
* Each repeat of each case runs in a **fresh Python process**, because peak memory (``ru_maxrss``) only ever grows
  inside one process. The child reports the peak RSS reached while importing libraries and loading the dataset
  (``baseline``) and the peak RSS after the analysis (``peak``), so ``peak - baseline`` is what the analysis added.
* Time covers the service call (preprocessing + fit + metrics, exactly what an API request pays for) and excludes
  dataset loading and HTTP. The child limits BLAS/OpenMP threads to the profile's ``cpu_threads`` like the server does.
* Caps come from the selected profile (default ``render``, the 512 MB-class deployment target). Use ``--profile local``
  to lift them. Results from this script describe the machine it ran on, not any hosting plan.

Usage::

    python scripts/benchmark.py                 # full matrix, 3 repeats
    python scripts/benchmark.py --quick         # small subset, 1 repeat
    python scripts/benchmark.py --profile local --repeats 5
    python scripts/benchmark.py --only fashion_mnist
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "benchmarks"
DOC_PATH = ROOT / "docs" / "BENCHMARKS.md"

# (dataset, algorithm, requested samples, settings). Settings are fixed, plain choices - not tuned for the numbers.
# Sample sizes are clipped to the dataset size and to the profile's cap inside the child.
FULL_MATRIX: list[tuple[str, str, int, dict]] = [
    ("fashion_mnist", "pca", 500, {"n_components": 120}),
    ("fashion_mnist", "pca", 1000, {"n_components": 120}),
    ("fashion_mnist", "pca", 2000, {"n_components": 120}),
    ("fashion_mnist", "tsne", 200, {"perplexity": 30, "max_iter": 500}),
    ("fashion_mnist", "tsne", 500, {"perplexity": 30, "max_iter": 500}),
    ("fashion_mnist", "compare", 500, {"perplexity": 30, "tsne_iter": 500}),
    ("digits", "pca", 1797, {"n_components": 30}),
    ("digits", "tsne", 500, {"perplexity": 30, "max_iter": 500}),
    ("breast_cancer", "pca", 569, {"n_components": 10}),
    ("breast_cancer", "tsne", 500, {"perplexity": 30, "max_iter": 500}),
    ("wine", "pca", 178, {"n_components": 5}),
    ("wine", "tsne", 178, {"perplexity": 20, "max_iter": 500}),
    ("iris", "pca", 150, {"n_components": 2}),
    ("iris", "tsne", 150, {"perplexity": 20, "max_iter": 500}),
    ("swiss_roll", "pca", 1500, {"n_components": 2}),
    ("swiss_roll", "tsne", 500, {"perplexity": 30, "max_iter": 500}),
    ("blobs", "pca", 1000, {"n_components": 5}),
    ("blobs", "tsne", 500, {"perplexity": 30, "max_iter": 500}),
]
QUICK_MATRIX = [c for c in FULL_MATRIX if c[0] in {"fashion_mnist", "iris"} and c[2] <= 500]


# ------------------------------------------------------------------ child process
def _rss_mb() -> float | None:
    """Peak resident set size of this process in MB (None where the ``resource`` module is unavailable, e.g. Windows)."""
    try:
        import resource
    except ImportError:
        return None
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(peak / (1024 * 1024 if sys.platform == "darwin" else 1024), 1)    # macOS reports bytes, Linux KB


def _pick(d: dict, *keys: str) -> dict:
    return {k: d[k] for k in keys if k in d and d[k] is not None}


def run_child(spec: dict) -> dict:
    sys.path.insert(0, str(ROOT))
    os.environ["DIMENLAB_PROFILE"] = spec["profile"]
    from config import Config
    from services import comparison, datasets, pca_service, tsne_service
    from utils.limits import ComputeSlot

    cfg = Config.from_env(log_level="WARNING")
    ds = datasets.load_dataset(spec["dataset"], cfg, "fit")
    caps = {"pca": cfg.max_pca_samples, "tsne": cfg.max_tsne_samples, "compare": cfg.max_compare_samples}
    n = min(spec["samples"], ds.X.shape[0], caps[spec["algorithm"]])
    raw = {"sample_size": n, "seed": 42, **spec["settings"]}          # scaling: the app's per-dataset default
    if spec["algorithm"] == "pca":
        parse, run = pca_service.parse_pca_params, pca_service.run_pca
    elif spec["algorithm"] == "tsne":
        parse, run = tsne_service.parse_tsne_params, tsne_service.run_tsne
    else:
        parse, run = comparison.parse_compare_params, comparison.run_comparison
        raw["methods"] = ["pca", "tsne"]
    params = parse(raw, cfg)
    baseline = _rss_mb()
    slot = ComputeSlot(cfg.cpu_threads)
    started = time.perf_counter()
    with slot.acquire():
        data, _warnings = run(ds, params, cfg)
    seconds = time.perf_counter() - started
    peak = _rss_mb()

    if spec["algorithm"] == "compare":
        out = {"samples": data["shared"]["samples"], "features": data["shared"]["input_features"]}
        for name in ("pca", "tsne"):
            m = data["methods"][name]
            out[f"{name}_seconds"] = round(m["runtime_seconds"], 4)
            for key in ("trustworthiness", "silhouette_labels"):
                if m["metrics"].get(key) is not None:
                    out[f"{name}_{key}"] = round(m["metrics"][key], 4)
        out["output_dims"] = data["shared"].get("output_dimensions", 2)
    else:
        out = {"samples": data["metrics"]["samples_processed"], "features": data["dimensions"]["original"], "output_dims": data["dimensions"]["output"]}
        out["scaling"] = data["params"].get("scaling")
        if spec["algorithm"] == "pca":
            out["svd_solver_used"] = data["params"].get("svd_solver_used")
        out.update({k: round(v, 6) if isinstance(v, float) else v for k, v in _pick(
            data["metrics"], "total_explained_variance", "reconstruction_mse", "reconstruction_mse_heldout",
            "kl_divergence", "trustworthiness", "iterations_run").items()})
    return {"seconds": seconds, "baseline_rss_mb": baseline, "peak_rss_mb": peak, **out}


# ------------------------------------------------------------------ parent process
def hardware() -> dict:
    cpu = platform.processor() or ""
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    mem = None
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal"):
                mem = round(int(line.split()[1]) / 1024 / 1024, 1)
                break
    except OSError:
        pass
    return {"platform": platform.platform(), "machine": platform.machine(), "cpu_model": cpu, "logical_cpus": os.cpu_count(),
            "memory_gb": mem, "python": platform.python_version()}


def library_versions() -> dict:
    import importlib.metadata as md
    out = {}
    for name in ("numpy", "scipy", "scikit-learn", "pandas", "threadpoolctl", "Flask"):
        try:
            out[name] = md.version(name)
        except md.PackageNotFoundError:
            out[name] = None
    return out


def run_case(case: tuple[str, str, int, dict], profile: str, repeats: int) -> dict:
    dataset, algorithm, samples, settings = case
    spec = {"dataset": dataset, "algorithm": algorithm, "samples": samples, "settings": settings, "profile": profile}
    runs = []
    for _ in range(repeats):
        proc = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--child", json.dumps(spec)], capture_output=True, text=True, cwd=str(ROOT), timeout=1800)
        if proc.returncode != 0:
            raise RuntimeError(f"benchmark child failed for {spec}:\n{proc.stderr[-1500:]}")
        runs.append(json.loads(proc.stdout.strip().splitlines()[-1]))
    secs = [r["seconds"] for r in runs]
    last = runs[-1]
    row = {
        "dataset": dataset, "algorithm": algorithm, "settings": settings, "repeats": repeats,
        "samples": last["samples"], "features": last["features"], "output_dims": last.get("output_dims"),
        "seconds_median": round(statistics.median(secs), 4), "seconds_min": round(min(secs), 4), "seconds_max": round(max(secs), 4),
        "baseline_rss_mb": last["baseline_rss_mb"], "peak_rss_mb": max(r["peak_rss_mb"] or 0 for r in runs) or None,
    }
    for key, value in last.items():
        if key not in {"seconds", "baseline_rss_mb", "peak_rss_mb", "samples", "features", "output_dims"}:
            row[key] = value
    return row


def write_outputs(meta: dict, rows: list[dict]) -> None:
    OUT_DIR.mkdir(exist_ok=True)
    (OUT_DIR / "results.json").write_text(json.dumps({"meta": meta, "results": rows}, indent=2), encoding="utf-8")
    fields: list[str] = []
    for r in rows:
        fields += [k for k in r if k not in fields]
    with (OUT_DIR / "results.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({**r, "settings": json.dumps(r["settings"], sort_keys=True)})


def _fmt(v, nd=3):
    return "-" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


def settings_text(r: dict) -> str:
    bits = [f"scaling {r['scaling']}"] if r.get("scaling") else []
    if r.get("svd_solver_used"):
        bits.append(f"solver {r['svd_solver_used']}")
    return ", ".join(bits) or "-"


def write_markdown(meta: dict, rows: list[dict]) -> None:
    hw, lib = meta["hardware"], meta["libraries"]
    lines = [
        "# Benchmarks (measured)", "",
        "Generated by `python scripts/benchmark.py`; every number below was measured on the machine described here. "
        "It is **not** a statement about Render, Hugging Face or any other host: re-run the script where you deploy.", "",
        f"- Run at (UTC): {meta['generated_utc']}", f"- Profile (sample caps): `{meta['profile']}`  |  repeats per case: {meta['repeats']}  |  seed 42, scaling = the app's default for each dataset (shown per row)",
        f"- Machine: {hw['cpu_model'] or hw['machine']}, {hw['logical_cpus']} logical CPUs, {_fmt(hw['memory_gb'], 1)} GB RAM, Python {hw['python']}",
        "- Libraries: " + ", ".join(f"{k} {v}" for k, v in lib.items() if v), "",
        "Time = the service call an API request pays for (preprocessing + fit + metrics), median of the repeats; dataset loading and HTTP excluded. "
        "Memory = peak resident set size of a fresh process; `baseline` is the peak RSS reached during imports and data loading, so `peak - baseline` is what the analysis added.", "",
        "| Dataset | Algorithm | Samples | Features | Median s (min-max) | Peak RSS MB (baseline) | Settings used | Quality metrics |", "|---|---|---:|---:|---|---|---|---|"]
    for r in rows:
        q = []
        if r["algorithm"] == "pca":
            q.append(f"{r['output_dims']} PCs, explained var {_fmt(r.get('total_explained_variance'))}, MSE {_fmt(r.get('reconstruction_mse'), 5)}")
            if r.get("reconstruction_mse_heldout") is not None:
                q.append(f"held-out MSE {_fmt(r['reconstruction_mse_heldout'], 5)}")
        elif r["algorithm"] == "tsne":
            q.append(f"KL {_fmt(r.get('kl_divergence'))}, trustworthiness {_fmt(r.get('trustworthiness'))}")
        else:
            q.append(f"PCA {_fmt(r.get('pca_seconds'))}s / trust {_fmt(r.get('pca_trustworthiness'))} / silhouette {_fmt(r.get('pca_silhouette_labels'))}; "
                     f"t-SNE {_fmt(r.get('tsne_seconds'))}s / trust {_fmt(r.get('tsne_trustworthiness'))} / silhouette {_fmt(r.get('tsne_silhouette_labels'))}")
        lines.append(f"| {r['dataset']} | {r['algorithm']} | {r['samples']} | {r['features']} | {r['seconds_median']:.3f} ({r['seconds_min']:.3f}-{r['seconds_max']:.3f}) "
                     f"| {_fmt(r['peak_rss_mb'], 1)} ({_fmt(r['baseline_rss_mb'], 1)}) | {settings_text(r)} | {'; '.join(q)} |")
    lines += ["", "## Reading these numbers honestly", "",
              "- t-SNE has no explained variance, reconstruction MSE or classification accuracy; those are never reported for it. Its KL divergence is only comparable between runs with the same data and settings.",
              "- Trustworthiness and silhouette in the comparison rows are computed on the same sample for both methods, using the known class labels (silhouette) and the original feature space (trustworthiness).",
              "- One machine, a handful of repeats, fixed seed: treat differences of a few percent as noise. Timings include BLAS threads limited to the profile's `cpu_threads`.",
              "- Where the solver is `randomized` (scikit-learn's automatic choice for a few components of a large matrix) explained variance is a slight under-estimate of the exact value, and MSE a slight over-estimate; the app flags this in its notes.",
              "- PCA reconstruction MSE is in the original feature units (Fashion-MNIST: normalised 0-1 pixels). MSE values are not comparable across datasets with different scales.",
              "- UMAP is optional and is deliberately not in this table: the first call in a fresh process includes numba JIT compilation, which would dominate a single-call timing and mislead. Do not read any UMAP-vs-t-SNE speed conclusion from DimenLab.", ""]
    DOC_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--child", help=argparse.SUPPRESS)
    ap.add_argument("--profile", choices=["render", "local"], default="render")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--quick", action="store_true", help="small subset, one repeat")
    ap.add_argument("--only", help="run only this dataset id")
    ap.add_argument("--no-markdown", action="store_true", help="do not write docs/BENCHMARKS.md")
    args = ap.parse_args()
    if args.child:
        print(json.dumps(run_child(json.loads(args.child))))
        return 0

    matrix = QUICK_MATRIX if args.quick else FULL_MATRIX
    if args.only:
        matrix = [c for c in matrix if c[0] == args.only]
    if not matrix:
        print("No cases selected.", file=sys.stderr)
        return 2
    repeats = 1 if args.quick else max(1, args.repeats)
    rows = []
    for i, case in enumerate(matrix, 1):
        print(f"[{i}/{len(matrix)}] {case[0]} {case[1]} n={case[2]} x{repeats}", flush=True)
        rows.append(run_case(case, args.profile, repeats))
        print(f"        median {rows[-1]['seconds_median']:.3f}s  peak RSS {rows[-1]['peak_rss_mb']} MB", flush=True)
    meta = {"generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "profile": args.profile, "repeats": repeats,
            "quick": args.quick, "hardware": hardware(), "libraries": library_versions()}
    write_outputs(meta, rows)
    if not args.no_markdown and not args.quick and not args.only:
        write_markdown(meta, rows)
    print(f"Wrote {OUT_DIR / 'results.json'} and {OUT_DIR / 'results.csv'}" + ("" if args.no_markdown or args.quick or args.only else f" and {DOC_PATH}"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
