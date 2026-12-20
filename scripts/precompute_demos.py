#!/usr/bin/env python
"""Generate the precomputed demo assets shipped with the deployable app.

Everything here is computed by the SAME service functions used for live runs
(``services.pca_service`` / ``tsne_service`` / ``comparison`` / ``reconstruction``),
so demo results are genuine. They are written with ``mode: "precomputed"`` plus
provenance (UTC time, hardware, library versions, parameters) and are always
labelled as precomputed in the UI.

Outputs (``data/precomputed/``):

* ``fashion_pca_model.npz`` - one PCA (200 components, exact SVD) fitted on the
  bundled Fashion-MNIST *fit* split, plus dataset-level reconstruction-MSE
  curves for k = 1..200 on the fit split (in-sample) and the held-out split.
* ``fashion_pca.json``      - PCA demo: 784 -> 120 features on 2,000 samples.
* ``fashion_tsne.json``     - t-SNE demo on the same 2,000 samples.
* ``fashion_compare.json``  - PCA vs t-SNE on the same samples.

Prerequisite: ``python scripts/prepare_data.py``.
Run:          ``python scripts/precompute_demos.py``  (takes about a minute)
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import scipy
import sklearn
from threadpoolctl import threadpool_limits

from config import Config
from services import comparison, pca_service, reconstruction, tsne_service
from services.datasets import load_dataset
from services.reconstruction import fit_reference_model, mse_curve
from utils.serialization import to_jsonable


def provenance(parameters: dict) -> dict:
    return {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "script": "scripts/precompute_demos.py",
        "note": "Computed OFFLINE on the developer machine (BLAS/OpenMP limited to 1 thread). These are real results, but they were not computed when you opened this page.",
        "hardware": {"platform": platform.platform(), "machine": platform.machine(), "python": platform.python_version(), "cpu_count": os.cpu_count()},
        "libraries": {"numpy": np.__version__, "scipy": scipy.__version__, "scikit-learn": sklearn.__version__},
        "parameters": parameters,
    }


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(to_jsonable(data), separators=(",", ":")), encoding="utf-8")
    print(f"[ok] {path.name}  ({path.stat().st_size / 1e3:.0f} KB)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--demo-samples", type=int, default=2000, help="samples for the PCA / t-SNE / comparison demos")
    ap.add_argument("--max-components", type=int, default=200, help="components of the shared reconstruction model")
    ap.add_argument("--tsne-iter", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    cfg = Config.from_env(max_pca_samples=max(args.demo_samples, 2000), max_pca_components=max(args.max_components, 200),
                          max_tsne_samples=args.demo_samples, max_tsne_iter=max(args.tsne_iter, 1000),
                          max_compare_samples=args.demo_samples, cpu_threads=1)
    out = cfg.precomputed_dir
    out.mkdir(parents=True, exist_ok=True)

    fit = load_dataset("fashion_mnist", cfg, "fit")
    held = load_dataset("fashion_mnist", cfg, "heldout")
    print(f"fit split: {fit.n_rows:,} images | held-out split: {held.n_rows:,} images")

    with threadpool_limits(limits=1):
        # 1. Shared reconstruction model + exact MSE curves for every k.
        K = min(args.max_components, fit.n_rows - 1, 784)
        t0 = time.perf_counter()
        model = fit_reference_model(fit.X, K, seed=args.seed)
        fit_s = time.perf_counter() - t0
        ks = list(range(1, K + 1))
        mse_fit = mse_curve(model, fit.X, fit.X, ks)
        mse_held = mse_curve(model, held.X, held.X, ks)
        meta = {"fit_samples": fit.n_rows, "heldout_samples": held.n_rows, "max_components": K, "solver": "full", "fit_seconds": round(fit_s, 3),
                "pixel_space": "normalised 0-1, unclipped, unscaled", **provenance({"n_components": K, "seed": args.seed})}
        np.savez_compressed(out / "fashion_pca_model.npz", components=model.components.astype(np.float32), mean=model.mean.astype(np.float32),
                            explained_variance=model.explained_variance, explained_variance_ratio=model.explained_variance_ratio,
                            mse_fit=np.asarray(mse_fit), mse_heldout=np.asarray(mse_held), meta=np.array(json.dumps(meta)))
        print(f"[ok] fashion_pca_model.npz  (K={K}, fit {fit_s:.1f}s) | MSE@120 in-sample={mse_fit[min(119, K - 1)]:.6f} held-out={mse_held[min(119, K - 1)]:.6f}")

        # 2. PCA demo: 784 -> 120 features on the sample (3 viz dims so both 2D and 3D plots can be drawn).
        params = pca_service.parse_pca_params({"dataset": "fashion_mnist", "n_components": 120, "sample_size": args.demo_samples, "seed": args.seed,
                                               "viz_dims": 3, "variance_targets": True}, cfg)
        data, _ = pca_service.run_pca(fit, params, cfg)
        data.update(mode="precomputed", provenance=provenance({"n_components": 120, "sample_size": args.demo_samples, "seed": args.seed}))
        write_json(out / "fashion_pca.json", data)

        # 3. t-SNE demo on the same rows.
        params = tsne_service.parse_tsne_params({"dataset": "fashion_mnist", "sample_size": args.demo_samples, "perplexity": 30, "max_iter": args.tsne_iter,
                                                 "seed": args.seed, "n_components": 2}, cfg)
        print(f"running t-SNE on {args.demo_samples:,} samples ...")
        data, _ = tsne_service.run_tsne(fit, params, cfg)
        data.update(mode="precomputed", provenance=provenance({"sample_size": args.demo_samples, "perplexity": 30, "max_iter": args.tsne_iter, "seed": args.seed}))
        write_json(out / "fashion_tsne.json", data)
        print(f"     t-SNE {data['timing']['fit_transform_seconds']:.1f}s | KL={data['metrics']['kl_divergence']:.3f} | trustworthiness={data['metrics']['trustworthiness']:.4f}")

        # 4. Comparison demo (identical sample, preprocessing, seed, 2 output dimensions).
        params = comparison.parse_compare_params({"dataset": "fashion_mnist", "sample_size": args.demo_samples, "seed": args.seed, "methods": ["pca", "tsne"],
                                                  "tsne_iter": args.tsne_iter}, cfg)
        data, _ = comparison.run_comparison(fit, params, cfg)
        data.update(mode="precomputed", provenance=provenance({"sample_size": args.demo_samples, "seed": args.seed, "methods": ["pca", "tsne"]}))
        write_json(out / "fashion_compare.json", data)
    print("done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
