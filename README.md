<div align="center">

# DimenLab

**Interactive Dimensionality Reduction, Image Compression & Visualization Studio**

*Explore High-Dimensional Data. Visualize the Invisible.*

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![Flask 3.1](https://img.shields.io/badge/Flask-3.1.3-000000?logo=flask&logoColor=white)
![scikit-learn 1.9](https://img.shields.io/badge/scikit--learn-1.9.1-F7931E?logo=scikitlearn&logoColor=white)
![NumPy 2.5](https://img.shields.io/badge/NumPy-2.5.5-013243?logo=numpy&logoColor=white)
![Pillow 13](https://img.shields.io/badge/Pillow-13.0.0-4B8BBE)
![Tests 251 passed](https://img.shields.io/badge/pytest-251%20passed%20%7C%201%20skipped-2ea44f)
![License MIT](https://img.shields.io/badge/License-MIT-blue)

</div>

---

DimenLab is a full-stack Python & Flask web application for exploring what dimensionality reduction and low-rank approximation actually do to data and images. It runs real **scikit-learn** PCA, t-SNE, and (optionally) UMAP alongside exact **NumPy** per-channel truncated SVD for live image compression — reporting each method's own mathematically honest metrics instead of forcing every algorithm onto one fake scoreboard.

Built with **Python, Flask, NumPy, Pandas, SciPy, scikit-learn, Pillow, HTML, CSS, vanilla ES modules, and vendored Plotly.js** — no React, no build step, no paid APIs, no database, and no external CDN dependencies.

> **Origin:** DimenLab extends an academic project (*Dimensionality Reduction for Visualization* — Fashion-MNIST, 784 pixel features, PCA 784 → 120 components, reconstruction MSE, and a t-SNE map of the 10 classes). The web studio, seven additional datasets, custom CSV pipeline, Image Compression Studio (SVD + Fashion-MNIST PCA), full-component PCA exports, optional UMAP, automated tests, and deployment configuration were built on top of that core.

---

## Highlights

- **11 interactive pages** with dark & light themes, responsive desktop/mobile navigation, keyboard accessibility, and strict Content-Security-Policy (`script-src 'self'`).
- **Live Image Compression Studio (`/image-compression`)** with two clearly separated methods:
  - **General-Purpose Truncated SVD (`A ≈ Uₖ Σₖ Vₖᵀ`)**: works on any photograph (RGB or grayscale) across 22+ safe raster formats (`JPG`, `JPEG`, `JFIF`, `MPO`, `PNG`, `APNG`, `WebP`, `AVIF`, `GIF`, `BMP`, `TIFF`, `ICO`, `PPM`/`PGM`/`PBM`/`PFM`, `TGA`, `PCX`, `QOI`, `JPEG 2000`, `DDS`, `SGI`, `XBM`, `XPM`, `ICNS`, `PSD`; optional `HEIC`/`HEIF` via `pillow-heif`).
  - **Fashion-MNIST PCA Reconstruction**: reuses the fitted 200-component Fashion-MNIST PCA model (`28 × 28` grayscale), displays original, preprocessed model input, reconstruction, and error heatmap separately, and never falsely classifies uploaded photos.
- **Honest scientific metrics**: unclipped reconstruction MSE/RMSE (in original feature units), zero-error-safe PSNR (`∞ dB (exact match)` — never invalid JSON), Gaussian-window SSIM (Wang et al., 2004), singular-value energy, separate display-clipped `[0, 1]` comparisons, and explicit distinction between mathematical scalar reduction (`k(H + W + 1)C` vs `HWC`) and actual encoded file sizes.
- **Streaming full-component PCA export (`POST /api/export/pca_full_csv`)**: download all `K` transformed components (e.g., all 120 `PC1..PC120` columns — not just the 2D/3D scatter coordinates), preserving row IDs and labels with OWASP formula-injection protection.
- **Production-minded safeguards**: in-memory-only uploads (never saved, cached, or logged — including clamping Pillow's `PIL` logger so EXIF tags are never emitted at DEBUG level), metadata-stripped PNG output (`IHDR`, `IDAT`, `IEND` only), decompression-bomb checks before decode, `ComputeSlot` single-job guard (HTTP 503 when busy), per-client rate limiting (HTTP 429), and bounded resource profiles (`render` and `local`).

---

## Live Image Compression Studio Samples

Five small, metadata-free original/procedural sample images (**246 KB total**) are bundled in `static/assets/samples/` so visitors can experiment immediately without uploading a file (credits in [DATASET_CREDITS.md](DATASET_CREDITS.md)):

| Clothing (SVD & Fashion PCA) | Animal (SVD) | Building (SVD) | Nature (SVD) | Grayscale (SVD) |
| :---: | :---: | :---: | :---: | :---: |
| <img src="static/assets/samples/sneaker.jpg" width="140" alt="Studio sneaker sample"> | <img src="static/assets/samples/cat.jpg" width="140" alt="Tabby cat sample"> | <img src="static/assets/samples/architecture.jpg" width="140" alt="Museum facade sample"> | <img src="static/assets/samples/alpine_lake.jpg" width="140" alt="Alpine lake sample"> | <img src="static/assets/samples/grayscale_target.png" width="140" alt="Grayscale calibration chart sample"> |
| `sneaker.jpg` (512×512 RGB) | `cat.jpg` (512×384 RGB) | `architecture.jpg` (512×384 RGB) | `alpine_lake.jpg` (512×384 RGB) | `grayscale_target.png` (512×512 L) |

Studio features include drag-and-drop & browse upload, immediate pre-processing resize notice **before** processing when exceeding limits, rank slider + numeric input + Low/Medium/High/Full presets (processing runs only on button click), Side-by-side / interactive Before–After slider / synchronized 1×–8× Magnify & Zoom views, pixel error heatmap with color legend, Plotly singular-value spectrum & cumulative energy chart, storage comparison bar chart, and downloads (**Reconstructed PNG**, **Compressed `.npz`**, **Experiment report JSON**, **Metrics JSON/CSV**, and **Printable report**).

---

## Pages

| Page | Route | Description |
|---|---|---|
| **Dashboard** | `/` | Precomputed Fashion-MNIST PCA & t-SNE demo, dataset facts, funnel summary, and quick links into every lab. |
| **Dataset Explorer** | `/datasets` | Overview, class balance, preview table, sample/mean images, summary stats, histograms, and correlation heatmaps. |
| **PCA Laboratory** | `/pca` | Interactive components, scaling, sample size, solver transparency (`svd_solver_used`), scree/variance/MSE curves, eigen-images/loadings, 2D/3D scatter, and full-component CSV export. |
| **t-SNE Laboratory** | `/tsne` | Perplexity, learning rate, iterations (`max_iter >= 300` floor), optional PCA pre-reduction, KL divergence, trustworthiness, and clickable point inspector. |
| **UMAP Laboratory** | `/umap` | Optional (`requirements-optional.txt`); displays clear install guidance when `umap-learn` is not installed. |
| **Algorithm Comparison** | `/comparison` | PCA vs t-SNE (vs UMAP) on the **exact same sample, preprocessing, seed, and output dimensions**, showing `N/A` where metrics do not apply. |
| **Image Reconstruction** | `/reconstruction` | Built-in Fashion-MNIST PCA reconstruction explorer with progressive gallery and in-sample vs held-out MSE curves. |
| **Image Compression Studio** | `/image-compression` | Custom image upload & 5 sample images with general-purpose truncated SVD and Fashion-MNIST PCA reconstruction. |
| **Custom Dataset** | `/custom` | Upload a CSV, select label/ID/feature columns, run PCA, t-SNE, or UMAP in memory, and export results safely. |
| **Learn** | `/learn` | Theory, mathematical equations, two interactive simulated demos, and live source snippets extracted via `inspect`. |
| **About** | `/about` | Project scope, credits, privacy policy, color-vision accessibility notes, and known limitations. |

---

## Built-in Datasets

| Dataset | Rows used | Features | Notes |
|---|---:|---:|---|
| **Fashion-MNIST** | 7,000 | 784 | Stratified bundled sample: 5,000 train (`fit` PCA) + 2,000 test (`heldout`). Official full dataset is 70,000 images (never overstated). |
| **scikit-learn Digits** | 1,797 | 64 | 8 × 8 grayscale handwritten digits, pixel range 0–16. |
| **Iris / Wine / Breast Cancer** | 150 / 178 / 569 | 4 / 13 / 30 | Classic tabular datasets (standardized by default). |
| **Swiss Roll / S-Curve / Blobs** | 1,500 / 1,500 / 1,000 | 3 / 3 / 10 | Deterministic synthetic manifolds and clusters (`seed=42`). |
| **Custom CSV** | up to 2,000 (`render`) | up to 1,000 | Processed in memory and discarded (20,000 rows on `local`). |

See [DATASET_CREDITS.md](DATASET_CREDITS.md) for full provenance and licences. Fashion-MNIST is MIT-licensed, Copyright © 2017 Zalando SE.

---

## Architecture

```mermaid
flowchart LR
  B["Browser<br/>Vanilla ES modules + Plotly.js"] -->|JSON / multipart| R["Flask Blueprints<br/>pages, api, uploads"]
  R --> V["Validators & Guards<br/>ComputeSlot, RateLimiter, LRU cache"]
  V --> S["Services<br/>pca, tsne, umap, comparison,<br/>reconstruction, image_compression,<br/>preprocessing, exports, datasets"]
  S --> M["Metrics<br/>MSE, RMSE, PSNR, SSIM,<br/>explained variance, trustworthiness, silhouette"]
  S --> D[("Bundled Assets<br/>Fashion-MNIST sample, precomputed demos,<br/>5 original sample images")]
```

- Routes stay thin — all math lives in `services/`.
- Heavy endpoints run inside `ComputeSlot` (one computation at a time, BLAS/OpenMP threads capped); concurrent heavy requests receive HTTP `503 busy`.
- Uploaded CSVs and images are never written to disk, cached, or logged.
- `app.js` loads once per page from `base.html` so theme switching, mobile drawer, and Escape focus handling work on every page including `/about` and `404`.
- Plotly.js and IBM Plex fonts are vendored under `static/` (zero external CDN requests).

---

## Methodology & Key Concepts

| Concept | What it actually does in DimenLab |
|---|---|
| **PCA** | Learns shared orthogonal directions across a *dataset* of rows (`Z = (X - μ) Vₖᵀ`, `X̂ = Z Vₖ + μ`). Reports `explained_variance_ratio`, `svd_solver_used`, and unclipped MSE (in-sample vs held-out). |
| **Truncated SVD** | Factorizes a *single* image matrix per channel directly (`A ≈ Uₖ Σₖ Vₖᵀ`), with no training set, preserving processed `H × W`. |
| **t-SNE / UMAP** | Non-linear neighborhood embeddings for visualization. They have **no** explained variance, reconstruction MSE, or classification accuracy (`N/A`, never `0`). t-SNE enforces `max_iter >= 300` because scikit-learn skips optimization at `<= 250` and emits sentinel `KL = 1.797e308`. |
| **Resolution vs Rank** | Resizing changes the pixel grid (`H × W`); rank-`k` truncation keeps the pixel grid fixed and discards smaller singular values. |
| **Mathematical vs File-Size Compression** | Low-rank SVD uses `k(H + W + 1)C` scalars vs `H × W × C` pixels (smaller only below break-even rank `⌊HW / (H + W + 1)⌋`). Storing float32 factors or saving a lossless PNG can still be **larger** than a compressed JPEG/WebP upload — DimenLab labels both separately and warns when a representation expands. |

**Image quality metrics (normalized `[0, 1]` pixel space, unclipped):**
- `MSE = mean((A - Â)²)` · `RMSE = √MSE` (also shown on `0–255` scale)
- `PSNR = 10 · log₁₀(1² / MSE)` (`∞ dB (exact match)` and JSON `null` when `MSE ≤ 1e-30`)
- `SSIM`: Wang et al. (2004) with 11×11 Gaussian window (`σ = 1.5`, `K₁ = 0.01`, `K₂ = 0.03`), averaged across channels for RGB

---

## Quick Start

Requires **Python 3.12**.

### Windows (PowerShell)

```powershell
git clone https://github.com/Nithin10180/DimenLab.git
cd DimenLab
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
python -m pytest

# Conservative Render-equivalent caps (512 px SVD, 2,000 PCA rows)
$env:DIMENLAB_PROFILE = "render"
flask --app wsgi run -p 5055          # open http://127.0.0.1:5055

# Larger local caps (1024 px SVD, 12,000 PCA rows, 20 MiB CSV)
$env:DIMENLAB_PROFILE = "local"
flask --app wsgi run -p 5055
```

### Linux / macOS

```bash
git clone https://github.com/Nithin10180/DimenLab.git
cd DimenLab
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
python -m pytest
flask --app wsgi run -p 5055          # open http://127.0.0.1:5055
```

### Optional Packages

```bash
# Enables UMAP Laboratory and 3-way comparison (pulls in numba/llvmlite)
pip install -r requirements-optional.txt

# Optional: Apple HEIC/HEIF photo decoding in Image Compression Studio
pip install pillow-heif
```

### Production-style Server (Linux)

```bash
gunicorn --config gunicorn.conf.py wsgi:app   # single gthread worker, 4 threads, binds 0.0.0.0:${PORT:-10000}
```

### Rebuilding Bundled Data (optional)

Precomputed demos and the 7,000-image Fashion-MNIST sample are already committed; nothing is downloaded at runtime.

```bash
python scripts/prepare_data.py        # downloads official Fashion-MNIST (~30 MB) into data/raw/
python scripts/precompute_demos.py    # regenerates data/precomputed/*
python scripts/benchmark.py           # runs fresh-process benchmarks -> benchmarks/ and docs/BENCHMARKS.md
```

---

## REST API

All JSON endpoints return the uniform envelope `{ "success", "data", "metadata", "warnings", "error" }`.

| Method & Path | Purpose |
|---|---|
| `GET /api/health` | Health probe (unthrottled, no compute, includes `umap_available`, `fashion_sample_available`, `compute_busy`) |
| `GET /api/limits` | Public profile limits used by UI controls |
| `GET /api/datasets`, `/api/datasets/<id>/summary`, `/preview`, `/rows/<row_id>` | Dataset metadata, statistics, previews, and point inspection |
| `GET /api/demo/<fashion_pca \| fashion_tsne \| fashion_compare \| fashion_reconstruction>` | Clearly labelled precomputed demo results |
| `POST /api/reduce/pca`, `/tsne`, `/umap` | Live reductions (JSON for built-in datasets; `multipart/form-data` for custom CSV) |
| `POST /api/compare` | Identical-sample side-by-side comparison |
| `POST /api/reconstruct` | Backward-compatible Fashion-MNIST PCA reconstruction |
| `GET /api/images/samples` | List the 5 bundled sample images |
| `POST /api/images/compress` | Live SVD compression or Fashion-MNIST PCA reconstruction (multipart upload or JSON `sample_id`) |
| `POST /api/images/compress/export-npz` | Download pickle-free `.npz` low-rank SVD factors or PCA latent coefficients |
| `POST /api/upload/preview` | Inspect a CSV upload in memory (multipart) |
| `POST /api/export/pca_full_csv` | Stream all `K` transformed PCA components (e.g., all 120 PCs) with row IDs & labels |
| `POST /api/export/<kind>` | `embedding_csv`, `variance_csv`, `config_json`, `metrics_json`, `metrics_csv`, `report` |

Example API calls:

```bash
# Compress the bundled museum facade sample at rank 30
curl -s -X POST http://127.0.0.1:5055/api/images/compress \
  -H "Content-Type: application/json" \
  -d '{"sample_id": "architecture", "method": "svd", "rank": 30}' | head -c 400

# Stream all 120 PCA components on 200 Fashion-MNIST rows
curl -s -X POST http://127.0.0.1:5055/api/export/pca_full_csv \
  -H "Content-Type: application/json" \
  -d '{"dataset": "fashion_mnist", "n_components": 120, "sample_size": 200, "variance_targets": true}' \
  -o fashion_120pcs.csv
```

---

## Verification & Benchmarks

| Check | Result |
|---|---|
| Automated pytest (`python -m pytest`) | **251 passed, 1 skipped** (Python 3.12.10, Windows 11; optional UMAP skipped). Covers numerical PCA vs scikit-learn, t-SNE 300-iter floor, SVD/SSIM/PSNR/MSE correctness, 22+ raster image formats/modes, mismatched extensions, EPS/SVG/HEIC guards, Pillow EXIF log suppression, privacy (zero disk writes/logs), concurrency (`503 busy`), rate limiting (`429`), `.npz` round-trip, and streaming full-PCA CSV export. |
| Browser QA (headless Chromium) | Verified across all 11 pages + `404` at `1440×900` and `390×844`, dark & light themes, zero horizontal overflow, mobile menu open/Escape close, oversized upload pre-resize notice (`900×675` → `512×384`), invalid `.txt` rejection, 16-bit TIFF server-decoded preview, misnamed WebP-as-JPG warning, Fashion-MNIST PCA 4-panel view, `.png`/`.npz` downloads, and full 120-PC CSV download (`2,001 × 123`). |
| Live JS syntax check | `node --check` passed on all 20 files under `static/js/`. |

### Measured Image Compression & Export Benchmarks (Windows 11, Python 3.12.10, `DIMENLAB_CPU_THREADS=1`)

Fresh Python process per repeat (3 repeats each except the single `1024×1024` run). Full core algorithm benchmarks on Linux are in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

| Workload | Profile | Processed dims | Median s | Peak RSS MB (base) | Python peak MB | Output / quality |
|---|---|---|---:|---:|---:|---|
| SVD (`sneaker.jpg` resized) | `render` | 256×256 RGB, `k=30` | 0.214 | 166.7 (151.7) | 14.3 | Energy 99.39%, PSNR 38.04 dB, SSIM 0.9559 |
| SVD (`architecture.jpg`) | `render` | 512×384 RGB, `k=50` | 0.657 | 195.6 (149.3) | 42.9 | Energy 99.50%, PSNR 28.52 dB, SSIM 0.7649 |
| SVD (`grayscale_target.png`) | `render` | 512×512 L, `k=50` | 0.438 | 188.9 (149.2) | 37.4 | Energy 99.77%, PSNR 31.46 dB, SSIM 0.9241 |
| SVD (`sneaker.jpg`) | `render` | 512×512 RGB, `k=50` | 0.935 | 209.0 (149.1) | 56.8 | Energy 99.16%, PSNR 36.57 dB, SSIM 0.9444 |
| SVD (`sneaker.jpg`, 1 run) | `local` | 1024×1024 RGB, `k=50` | 8.311 | 374.3 (149.6) | 223.5 | Energy 99.34%, PSNR 37.66 dB, SSIM 0.9506 |
| Fashion-MNIST PCA | `render` | 28×28 L, `k=50` | 0.162 | 170.7 (149.1) | 19.3 | Model var 86.50%, PSNR 26.92 dB, SSIM 0.6202 |
| Full PCA CSV export | `render` | 2000×120 | 3.344 | 216.1 (185.7) | 23.0 | 2.25 MB streamed CSV |

These measurements explain why the `render` profile caps processed images at **512 px** (~209 MB peak RSS vs ~374 MB at 1024 px).

---

## Deploying to Render

DimenLab ships ready for a single free-tier Python web service via [render.yaml](render.yaml) and [.python-version](.python-version) (`3.12`).

1. Go to **Render Dashboard → New → Blueprint** and connect `https://github.com/Nithin10180/DimenLab`.
2. Render applies `render.yaml`:
   - `buildCommand: pip install -r requirements.txt`
   - `startCommand: gunicorn --config gunicorn.conf.py wsgi:app`
   - `healthCheckPath: /api/health`
   - `DIMENLAB_ENV=production`, `DIMENLAB_PROFILE=render`, `DIMENLAB_TRUST_PROXY=true`, `DIMENLAB_CPU_THREADS=1`, `DIMENLAB_MAX_IMAGE_DIMENSION=512`
3. Once deployed, confirm `GET /api/health` returns `"status": "ok"` and `"fashion_sample_available": true`, then test `/image-compression` and `/pca`.

See [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) for full configuration variables, troubleshooting, and Docker instructions (`docker build -t dimenlab . && docker run --rm -p 10000:10000 dimenlab`).

---

## Configuration (`DIMENLAB_*`)

All limits are environment-driven (see [.env.example](.env.example)):

| Variable | `render` default | `local` default | Purpose |
|---|---:|---:|---|
| `DIMENLAB_PROFILE` | `render` | — | Profile selector (`render` or `local`) |
| `DIMENLAB_MAX_PCA_SAMPLES` / `_COMPONENTS` | 2,000 / 200 | 12,000 / 784 | PCA limits |
| `DIMENLAB_MAX_PCA_EXPORT_CELLS` | 400,000 | 4,000,000 | Streaming full-PCA CSV cap |
| `DIMENLAB_MAX_TSNE_SAMPLES` / `_ITER` | 500 / 750 | 5,000 / 2,000 | t-SNE caps (`min_iter` floor is always 300) |
| `DIMENLAB_MAX_UPLOAD_BYTES` / `_ROWS` / `_FEATURES` | 2 MiB / 2,000 / 1,000 | 20 MiB / 20,000 / 1,000 | Custom CSV limits |
| `DIMENLAB_MAX_IMAGE_UPLOAD_BYTES` / `_DIMENSION` | 4 MiB / 512 px | 15 MiB / 1,024 px | Image upload & max processed side |
| `DIMENLAB_MAX_IMAGE_PIXELS` / `_RAW_DIM` / `_SVD_RANK` | 20M / 8,192 / 512 | 40M / 16,384 / 1,024 | Decompression-bomb & SVD rank caps |
| `DIMENLAB_CPU_THREADS` / `DIMENLAB_WORKERS` | 1 / 1 | 2 / 1 | Keep workers at 1 (in-process guard & rate limiter) |

---

## Security & Privacy

- **Zero persistence**: uploaded CSVs and images are processed purely in memory, never written to disk, cached, or logged.
- **Metadata & log hygiene**: output PNGs contain only `IHDR`, `IDAT`, and `IEND` chunks; Pillow's `PIL` logger is clamped to `WARNING` so raw EXIF tags cannot leak in `DEBUG` logs.
- **Safe decoding**: strict raster allowlist passed to `Image.open(..., formats=...)`, pre-decode pixel/dimension decompression-bomb checks, magic-byte blocking for executables/archives/PDF/PostScript/SVG/HTML, and no `pickle`/`allow_pickle=True`.
- **Web & export hardening**: `script-src 'self'` CSP, `nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, Jinja autoescaping, OWASP CSV formula-injection neutralization, per-client rate limiting, and zero stack traces returned to clients.

---

## Status & Known Limitations

- **Not yet deployed** to Render; **Docker image not yet built** (Docker Desktop daemon was not running on the development host); `v1.1.1` was not re-run under Linux Gunicorn here (`v1.0.0` was previously smoke-tested under Linux Gunicorn).
- **Optional UMAP** tests were not re-run with `umap-learn` installed in this environment.
- **HEIC/HEIF** requires optional `pillow-heif`; vector **SVG/SVGZ** must be exported as raster before SVD.
- **Browser checks** ran in headless Chromium; Safari, Firefox, real phones, and screen readers have not been tested.
- **Benchmarks** are from local/sandbox hardware, not Render's 0.1-CPU free instance.
- Full-component PCA CSV export recomputes the deterministic PCA fit server-side (bounded by `DIMENLAB_MAX_PCA_EXPORT_CELLS`) so large matrices are never echoed through JSON.
- The 8-hue categorical palette is supplemented with diamond markers (classes 9–10), cluster labels, hover text, and filterable legends (details on `/about`).

---

## Resume-Ready Description

> **DimenLab — Interactive Dimensionality Reduction & Image Compression Studio** *(Python, Flask, scikit-learn, NumPy, SciPy, Pillow, Plotly.js)*
> - Built a full-stack ML studio for PCA, t-SNE, optional UMAP, custom CSV analysis, and live image compression supporting **22+ raster image formats** via exact per-channel truncated SVD (`A ≈ UₖΣₖVₖᵀ`) alongside a precomputed 28×28 Fashion-MNIST PCA model.
> - Engineered honest, method-appropriate evaluation: unclipped MSE/RMSE, zero-error-safe PSNR (`∞ dB`), Gaussian-window SSIM, singular-value energy curves, and separate tracking of mathematical scalar reduction vs actual encoded file size and float32 factor storage.
> - Implemented streaming full-component PCA CSV exports (`POST /api/export/pca_full_csv`), delivering all `K` reduced features (e.g., 2,000 × 120 PCs) with OWASP formula-injection protection and bounded memory.
> - Hardened for low-memory public hosting with in-memory-only uploads, strict raster allowlists, decompression-bomb protection, EXIF stripping and `PIL` logger clamping, CSP (`script-src 'self'`), rate limiting, and `ComputeSlot` concurrency protection; verified with **251 passing pytest tests**, headless Chromium QA, and cross-resolution benchmarking (512 px: ~209 MB RSS vs 1024 px: ~374 MB RSS).

---

## Documentation

- [AGENTS.md](AGENTS.md) — non-negotiable engineering rules and layout guide
- [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) — Render Blueprint, env vars, troubleshooting, Docker notes
- [docs/BENCHMARKS.md](docs/BENCHMARKS.md) — measured timings and peak RSS across datasets and image sizes
- [docs/FRONTEND_CHECKLIST.md](docs/FRONTEND_CHECKLIST.md) — manual browser QA checklist
- [docs/INTERVIEW_GUIDE.md](docs/INTERVIEW_GUIDE.md) — architecture walkthrough, trade-offs, and Q&A
- [DATASET_CREDITS.md](DATASET_CREDITS.md) — dataset & sample image provenance and licences

## License

MIT — see [LICENSE](LICENSE). Copyright © 2026 Nithin10180.
