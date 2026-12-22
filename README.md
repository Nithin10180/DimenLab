# DimenLab — Interactive Dimensionality Reduction, Image Compression & Restoration Studio

[![Live Demo](https://img.shields.io/badge/Live%20Demo-dimenlab.onrender.com-16a34a?logo=render&logoColor=white)](https://dimenlab.onrender.com/)
[![CI Tests](https://github.com/Nithin10180/DimenLab/actions/workflows/tests.yml/badge.svg)](https://github.com/Nithin10180/DimenLab/actions/workflows/tests.yml)
![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![Flask 3.1](https://img.shields.io/badge/Flask-3.1-000000?logo=flask&logoColor=white)
![Version v3.0.0](https://img.shields.io/badge/Version-v3.0.0-4f46e5)

**Live Demo:** <https://dimenlab.onrender.com/> *(hosted on Render free tier — first request after ~15 min idle takes ~1 min to wake up)*

**DimenLab** is an interactive machine learning, classical computer vision, and image studio web application for exploring **PCA**, **t-SNE**, optional **UMAP**, **Truncated SVD**, **lossy codec compression**, and **in-memory image restoration / enhancement / upscaling / batch processing** — built with pure Python, Flask, NumPy, SciPy, scikit-learn, Pillow, vanilla ES-module JavaScript, and self-hosted Plotly.js.

No React, no Next.js, no database, no paid APIs, no PyTorch/TensorFlow/OpenCV bloat, no external AI calls, and no CDN dependencies.

> **Live deployment verified (2026-12-22):** `GET https://dimenlab.onrender.com/api/health` returned `200 OK` (`version: "3.0.0"`, `profile: "render"`, `fashion_sample_available: true`, `umap_available: false`); `/`, `/image-restoration`, `/image-compression`, and `/api/restore/capabilities` all returned `200 OK` (`onnxruntime_installed: false` on the lightweight Render build — classical Restore Clarity modes are active). Every metric, benchmark, and screenshot below was genuinely computed and captured.

---

## Screenshots

Captured directly from a running local DimenLab v3.0.0 / v2.0.0 server:

![Image Restoration Studio in Clean Light Editorial theme](docs/screenshots/restoration_studio_light.png)

| Dark Mode (`/image-restoration`) | Narrow Mobile (`320 px`, zero overflow) |
|---|---|
| ![Image Restoration Studio in Zinc Dark mode](docs/screenshots/restoration_studio_dark.png) | ![Image Restoration Studio at 320px width](docs/screenshots/restoration_mobile_320.png) |

| Image Compression Studio (`/image-compression`) | Interactive 6×6 SVD Demo (`/learn`) |
|---|---|
| ![Image Compression Studio in Clean Light Editorial theme](docs/screenshots/studio_editorial_light.png) | ![Step-by-step 6x6 SVD matrix reconstruction demo on /learn](docs/screenshots/learn_svd_demo.png) |

---

## Problem Statement

Dimensionality reduction is easy to run blindly and easy to misinterpret:

- Teams plot 2D **t-SNE** embeddings and read cluster gaps or areas as true distances.
- Notebooks clip reconstructed pixel values to `[0, 1]` before computing MSE, silently hiding real reconstruction error.
- Tutorials equate rank-`k` **SVD** matrix factorization with actual JPEG/WebP **file-size compression** (even when lossless PNG output is larger than the uploaded JPEG).
- Web upload endpoints claim "in-memory only" while Werkzeug quietly spools uploads above **500 KB** to disk temporary files.

**DimenLab v3.0.0** solves these directly through transparent math, honest metric accounting, strict privacy engineering, classical & optional ONNX AI image restoration, and interactive visual explanations.

---

## What's New in v3.0.0

- **Image Restoration Studio (`/image-restoration`)** — Dedicated 3-column desktop workspace (tools left, interactive preview center, diagnostics/metrics/downloads right) with drag-drop, browse, clipboard paste (`Ctrl+V`), Original / Result / Split (sync pan) / Slider divider / Diff Heatmap views, zoom (`−`/`+`/`Fit`/`100%`), fullscreen (`Esc`), bounded 10-state **Undo / Redo**, and chained pipelines (up to 10 sequential operations). Shortcut routes: `/image-enhancement` (`Color` tab), `/image-upscaling` (`Upscale` tab), `/image-utilities` (`Image Utilities` tab).
- **Restore Clarity (Blind Masked Wiener + Optional Local ONNX AI)** — Default `Clarity` tab using blind self-reblur Gaussian σ estimation, directional anisotropy detection (`gx²/gy²`), smooth foreground subject masking (protects bokeh, skies & studio backdrops), offset-safe YCbCr chroma cleanup, and anti-ringing clamping across **`Natural`** (`3×3`, zero halos), **`Balanced`** (`5×5` multi-scale, default), **`Strong`** (`5×5` multi-scale), and optional **`AI restoration`** (`65% Multi-Scale Blind Wiener + 35% OpenCV Zoo NAFNet MIT` via `requirements-ai.txt`, cleanly returning HTTP `501` when absent on Render).
- **Classical Deblurring & Denoising** — Reflect-padded FFT **Wiener deconvolution**, bounded **Richardson-Lucy deconvolution**, unsharp masking, Sobel-gated edge sharpening, Gaussian/motion PSF models, presets (`mild_blur`, `moderate_blur`, `strong_blur`, `motion_blur`, `document_blur`, `auto`), and **Gaussian, Median, vectorized Bilateral, and bounded Non-Local Means** denoising — all pure NumPy + SciPy + Pillow.
- **One-Click Rule-Based Auto Enhance** — Deterministic analyzer measuring brightness, contrast, dynamic range, Sobel edge strength, Laplacian variance, Immerkaer noise estimate, and color cast. Skips sharpening on already-sharp/constant images, **skips gray-world white balance on richly saturated scenes** (`mean_saturation >= 0.42`, preserving golden bokeh & natural lighting), routes clean blurred photos to subject-masked `clarity ('natural')`, and reports exact *Applied* vs *Skipped* steps (no AI API, no fake quality percentages).
- **Color, Low-Light, Old Photo & Document Presets** — Exposure, brightness, contrast, gamma, shadows, highlights, luminance histogram equalization, genuine bilinear tiled **CLAHE** (YCbCr luminance so hues remain faithful), clamped gray-world white balance, luma-preserving saturation, faded-photo recovery, and document cleanup (illumination division, adaptive thresholding, manual 4-corner DLT homography perspective correction — never invents unreadable text).
- **Image Upscaling (Conventional, Honestly Labeled)** — `1.5×`, `2×`, `3×`, `4×`, and `custom` resolution via Bicubic or Lanczos interpolation + optional controlled sharpening, strictly capped at `max_output_pixels` (`4 MP` on `render`, `16 MP` on `local`). Optional neural SR (e.g. Real-ESRGAN) is honestly reported via `/api/restore/capabilities` as excluded from the lightweight Render build.
- **Batch Image Processing (Sequential + Client-Side ZIP)** — Up to `max_batch_images` (`8` on `render`, `24` on `local`) processed sequentially with `AbortController` cancel support, separate Success/Failed tables, individual downloads, and pure-JS CRC32 **Download All (ZIP)**.
- **Synthetic Degradation & Full-Reference Demo Lab** — Degrades a clean built-in sample with synthetic Gaussian or motion blur (+ optional noise), restores it, and reports genuine full-reference **MSE, RMSE, PSNR, and SSIM** deltas (including honest warnings when low-regularization ringing drops SSIM despite higher PSNR!). User uploads intentionally withhold PSNR/SSIM/MSE against blurry inputs.
- **Universal Download System (`static/js/downloads.js`)** — Every lab & studio now offers exact-resolution downloads (`PNG`, `JPEG`, `WebP`, `CSV`, `JSON`, `.npz`, printable PDF report, offline standalone HTML chart snapshot, canvas side-by-side comparison PNG, and **Download All (ZIP)** with `DimenLab_<Op>_<Params>_<W>x<H>.<ext>` naming). Server also provides `POST /api/export/zip` with strict allowlisting and traversal protection.
- **Grouped Collapsible Sidebar & Experiments Page (`/experiments`)** — Native keyboard-accessible `<details class="nav-group">` sections (`Dashboard`, `Machine Learning Labs`, `Image Studio`, `Experiments`, `Learn`), mobile drawer close (`×`) button, and dedicated metadata-only history browser.

## Core v2.0.0 Highlights (Preserved)

- **Intelligent Automatic Rank Advisor** — Four modes (`Manual`, `Max Compression`, `Balanced`, `Max Quality`) across energy targets `80%, 85%, 90%, 95%, 97%, 99%, 99.5%`, using exact cumulative squared singular-value energy with explicit RGB aggregation formulas and zero/constant matrix handling.
- **Multi-Rank SVD Comparison Gallery** — Computes thin SVD **once** per image and reuses `(U, Σ, Vᵀ)` across valid ranks (`5, 10, 20, 50, 100, 150, 200, full`). Includes per-card MSE/RMSE/PSNR/SSIM/energy/storage, synchronized comparison slider + zoom, and **5 interactive Plotly charts**.
- **Fair PCA vs SVD Comparison (28×28 grayscale)** — Runs Fashion-MNIST PCA and per-image truncated SVD on identical `28×28` pixels, uses a shared error-heatmap color scale, exposes PCA's `615.6 KB` shared model overhead vs SVD's `0 B`, and shows a **matched-storage-budget sweep** (`r×57` SVD scalars vs `k` PCA latent floats).
- **Target File Size Compression (Codec Mode)** — Bounded binary search over encoder quality `[5, 95]` for downloadable **JPEG** and **WebP** targets (`50 KB`, `100 KB`, `200 KB`, `500 KB`, `1 MB`, or custom), with **explicit user consent** before proportional downscaling and honest reporting when a target cannot be met.
- **Lightweight Image Utilities** — Format conversion (`PNG`, `JPEG`, `WebP`), RGB → grayscale, resize by dimensions or percentage (aspect ratio preserved), transparent PNG → JPEG white background flattening, EXIF orientation correction, and full metadata stripping.
- **Deterministic Result Interpretation** — Rule-based Python interpreter attached to SVD, Fashion PCA, Target File Size, PCA, t-SNE, UMAP, and Algorithm Comparison results, with beginner-friendly takeaways plus an expandable **Technical / interview explanation**.
- **Interactive Mathematical Learning (`/learn`)** — Live 2D PCA explorer (3 datasets, real `2×2` covariance matrix, eigenvalues, eigenvectors, rotated PC1/PC2 view, reconstruction MSE) and a step-by-step **6×6 SVD matrix reconstruction demo** using pure-JS Jacobi eigendecomposition.
- **Metadata-Only Browser History (`localStorage`)** — Stores up to 25 scalar experiment summaries locally (never images, filenames, CSV contents, or personal data) with compare (up to 4 runs), restore params, delete, clear all, and JSON / formula-safe CSV exports.
- **Upgraded Printable PDF Report** — DimenLab branding, deterministic interpretation, technical explanation, methodology, limitations, and strictly validated bounded raster previews.
- **True Zero-Disk-Spool Privacy (`InMemoryRequest`)** — Fixes Werkzeug's silent 500 KB `SpooledTemporaryFile` disk spill by forcing bounded multipart uploads into `io.BytesIO()`. Verified by automated test on >550 KB PNG and CSV uploads.
- **Memory-Safe `float32` Path & 4K Limit Tuning** — Uses `float64` thin SVD up to 512 px and `float32` above 512 px (**2.3× faster** at `1024×1024` RGB); `render` profile tuned to `9 MP` / `6000 px` raw decode cap for safe headroom under 512 MB RAM.

---

## Core Modules & Features

- **Dashboard** — Precomputed Fashion-MNIST PCA/t-SNE hero plot, official vs bundled dataset transparency, and direct **Try Sample Image** CTA.
- **Image Compression Studio (`/image-compression`)** — 5-tab live studio supporting 22+ safe raster formats (`JPG`, `JPEG`, `PNG`, `WebP`, `AVIF`, `GIF`, `BMP`, `TIFF`, `ICO`, `PPM`, `TGA`, `PCX`, `QOI`, `JPEG 2000`, `MPO`, `DDS`, `SGI`, etc.; optional `pillow-heif` for HEIC/HEIF; clear SVG refusal) with 5 original bundled sample images (zero copyrighted third-party photos).
- **PCA Laboratory (`/pca`)** — Explained variance, scree plot, eigenvalue/loading heatmaps or eigen-images, variance target table (90/95/99%), unclipped in-sample vs held-out MSE, and streaming **full-component PCA CSV export** (all `K` PCs, e.g. all 120 components).
- **t-SNE Laboratory (`/tsne`)** — `max_iter >= 300` enforced to prevent scikit-learn's early-exaggeration sentinel KL bug (`1.8e308`), perplexity validation, KL divergence, and trustworthiness (`N/A` where metrics do not apply).
- **UMAP Laboratory (`/umap`)** — Optional (`requirements-optional.txt`), cleanly lazy-loaded with clear install guidance when absent.
- **Algorithm Comparison (`/comparison`)** — Identical sample IDs, scaling, seed, and output dimensions across PCA, t-SNE, and optional UMAP.
- **Image Reconstruction (`/reconstruction`)** — Interactive Fashion-MNIST clothing sample explorer comparing in-sample vs held-out reconstructions.
- **Dataset Explorer (`/datasets`) & Custom CSV (`/custom`)** — 8 built-in datasets plus in-memory CSV upload with automatic column typing and formula-safe exports.
- **Learn (`/learn`) & About (`/about`)** — Live source-extracted code snippets, interactive math labs, credits, and honest limitations.

---

## Architecture

```mermaid
flowchart LR
  Browser["Browser (Vanilla ES Modules + Plotly.js + localStorage history)"]
  Flask["Flask App Factory (app.py + InMemoryRequest + CSP)"]
  Routes["Blueprints: pages.py | api.py | uploads.py"]
  Guard["Guards: RateLimiter + ComputeSlot + BoundedCache"]
  Services["Services: pca | tsne | umap | comparison | image_compression | image_studio_ext | image_restoration | ai_restoration (opt) | interpretation | exports"]
  Data["Bundled Assets: 7k Fashion-MNIST sample + 5 sample images + precomputed JSON"]

  Browser -->|HTTPS / JSON / multipart| Flask
  Flask --> Routes
  Routes --> Guard
  Guard --> Services
  Services --> Data
```

---

## Mathematical Methodology

| Method | Equation / Mechanism | Storage / Key Metric |
|---|---|---|
| **Truncated SVD** | `A ≈ Uₖ Σₖ Vₖᵀ` per channel (no training data) | `k(H + W + 1)C` scalars vs `HWC`; break-even `k = ⌊HW / (H + W + 1)⌋` |
| **Frobenius Energy Ratio** | `E(k) = (Σᵢ≤ₖ σᵢ²) / (Σᵢ≤ᵣ σᵢ²)` (summed across R, G, B for color images) | Mathematical energy ratio (not accuracy or guaranteed perceptual sharpness) |
| **Fashion-MNIST PCA** | `z = (x − μ) Vₖᵀ`, `x̂ = z Vₖ + μ` (clothing-only basis, 784 → `k`) | `k` latent floats per image + `157,584` shared float32 model overhead (`615.6 KB`) |
| **Error Metrics (Unclipped)** | `MSE = mean((A − Â)²)`, `RMSE = √MSE`, `PSNR = 10 log₁₀(1 / MSE)` | JSON-safe zero-error threshold (`MSE ≤ 1e-26` → `psnr_db: null`, `"∞ dB (exact match)"`) |
| **SSIM** | Wang et al. (2004), Gaussian window `σ = 1.5` (11×11), per channel | Range `[-1, 1]`, measured unclipped on `[0, 1]` pixel range |
| **Target File Size (Codec)** | Bounded binary search over JPEG / WebP quality `[5, 95]` | Actual encoded bytes vs target bytes (entropy/DCT/VP8 coding, distinct from SVD) |

---

## Technology Stack

- **Backend:** Python 3.12, Flask 3.1, Gunicorn, NumPy, SciPy, scikit-learn, Pandas, Pillow 13.0.0, `threadpoolctl`
- **Optional:** `umap-learn` (`requirements-optional.txt`), `pillow-heif` (for HEIC/HEIF)
- **Frontend:** HTML5 (Jinja2), CSS3 (dark/light tokens, responsive `320 px`–`1920 px`), vanilla ES-module JavaScript, vendored Plotly.js & IBM Plex fonts
- **Testing & CI:** pytest (**312 passed, 1 skipped** locally without `umap-learn`), GitHub Actions (`.github/workflows/tests.yml` with `workflow_dispatch`, pytest, `gunicorn --check-config`, and live Linux Gunicorn smoke test covering v3 routes & capabilities)
- **Optional Local AI (`requirements-ai.txt`):** `onnxruntime` CPU only (excluded from Render `requirements.txt`). Supports local `deblurring_nafnet_2025may.onnx` (MIT) and `realesr-general-x4v3.onnx` (BSD-3-Clause) inside git-ignored `models/` or `DIMENLAB_AI_MODELS_DIR`.

---

## Local Setup & Execution

### Windows PowerShell

```powershell
git clone https://github.com/Nithin10180/DimenLab.git
cd DimenLab
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
python -m pytest -ra
$env:DIMENLAB_PROFILE = "render"
flask --app wsgi run -p 5055
```

Open <http://127.0.0.1:5055>. For higher local limits (`1024 px` SVD, `12,000` PCA samples, `4M` CSV export cells), set `$env:DIMENLAB_PROFILE = "local"`.

### Linux / macOS

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
python -m pytest -ra
gunicorn --config gunicorn.conf.py wsgi:app
```

---

## Key API Endpoints

All JSON responses follow `{success, data, metadata, warnings, error}`.

| Method & Path | Purpose |
|---|---|
| `GET /api/health` | Lightweight health probe (`200 OK`, unthrottled, no compute) |
| `GET /api/limits` | Public profile limits powering UI sliders |
| `GET /api/images/samples` | Lists the 5 bundled sample photographs |
| `POST /api/images/compress` | Truncated SVD (manual or auto energy target) or Fashion-MNIST PCA |
| `POST /api/images/compress/export-npz` | Pickle-free `.npz` archive of low-rank factors or PCA coefficients |
| `POST /api/images/compare-ranks` | Single-SVD multi-rank gallery + 5 metric/size chart series |
| `POST /api/images/compare-pca-svd` | Fair `28×28` PCA vs SVD comparison + matched-budget table |
| `POST /api/images/target-size` | Bounded JPEG / WebP quality-search target file-size compression |
| `POST /api/images/utility` | Format convert, grayscale, resize, EXIF orient & metadata strip |
| `POST /api/reduce/pca`, `/tsne`, `/umap` | Live dimensionality reduction + deterministic `interpretation` |
| `POST /api/compare` | Apples-to-apples multi-method comparison on identical rows & seed |
| `GET /api/restore/capabilities` | Reports classical methods, optional ONNX AI status & profile limits |
| `POST /api/restore/clarity` | Subject-masked blind clarity (`natural`, `balanced`, `strong`, optional `ai`) |
| `POST /api/restore/analyze` | No-reference diagnostics + conservative Auto Enhance recommendation |
| `POST /api/restore/apply` | Chained restoration / denoise / color / doc / upscale pipeline |
| `POST /api/restore/auto` | One-click rule-based Auto Enhance (with applied/skipped explanation) |
| `POST /api/restore/demo` | Clean-sample synthetic blur/noise + full-reference MSE/PSNR/SSIM test |
| `POST /api/export/zip` | Safe in-memory deflated ZIP export (allowlisted MIME URIs, 32 files / 12 MB cap) |
| `POST /api/export/pca_full_csv` | Streams all `K` transformed PCA components (formula-safe CSV) |
| `POST /api/export/<kind>` | `embedding_csv`, `variance_csv`, `config_json`, `metrics_json`, `metrics_csv`, `report` |

---

## Measured Benchmarks (Summary)

Windows 11, Python 3.12.10, `DIMENLAB_CPU_THREADS=1`, isolated clean subprocess per workload (see [docs/BENCHMARKS.md](docs/BENCHMARKS.md) for full methodology and Linux sandbox baselines — **do not treat local numbers as Render production guarantees**):

| Workload | Profile | Time (s) | Peak RSS (MB) | Notes |
|---|---|---:|---:|---|
| Idle startup | `render` | — | 152.6 | After `create_app(render)` |
| 2400×1800 JPEG → 512×384 SVD | `render` | 0.541 | 205.9 | `float64`, 1.21 MB upload |
| 4K `3840×2160` JPEG → 100 KB target | `render` | 0.767 | 339.5 | 2.33 MB upload → 94.6 KB JPEG (`uint8`) |
| 512×512 RGB SVD (`k=50`) | `render` | 0.778 | 222.4 | `float64`, PSNR 29.97 dB |
| 512×512 Grayscale SVD (`k=50`) | `render` | 0.289 | 195.2 | `float64`, PSNR 31.65 dB |
| 1024×1024 RGB SVD (`k=50`) | `local` | 3.581 | 404.8 | `float32` (**2.3× faster** than v1.1.1 `float64` 8.311 s) |
| Multi-rank gallery (`512×384`, 8 ranks) | `render` | 1.325 | 192.6 | SVD ran **once** in 0.143 s |
| PCA vs SVD (`28×28`) | `render` | 0.025 | 168.4 | Shared pixel grid |
| Live PCA (`2000×784 → 120`) | `render` | 0.591 | 251.2 | Fashion-MNIST sample |
| Full PCA CSV export (`2000×120`) | `render` | 0.687 | 191.7 | 2.30 MB streamed CSV |
| Live t-SNE (`500×784`, 500 iter) | `render` | 0.957 | 189.1 | Barnes-Hut |
| Concurrent busy guard | `render` | 0.021 | — | Returns HTTP `503 busy` |
| Wiener deblur `1024×768` RGB | `render` | 1.543 | 276.2 | `float32`, v3.0.0 |
| Richardson-Lucy `1024×768` (12 iter) | `render` | 2.971 | 277.4 | `float32`, v3.0.0 |
| Bilateral denoise `1024×768` RGB | `render` | 5.912 | 276.9 | Edge-preserving, v3.0.0 |
| NLM denoise `512×384` RGB | `render` | 0.771 | 183.8 | Patch-based, v3.0.0 |
| Lanczos `2×` (`2048×1536`, 3.15 MP) | `render` | 5.828 | 395.5 | Below 4 MP cap, v3.0.0 |
| Sequential batch (`4 × Auto Enhance`) | `render` | 3.689 | 207.0 | `640×480`, zero RAM growth |

---

## Privacy & Security

- **Zero disk spooling:** Custom `InMemoryRequest` routes multipart uploads to `io.BytesIO()` instead of Werkzeug's 500 KB `SpooledTemporaryFile`.
- **No logging or caching of user data:** Uploaded images and CSVs are never cached; `PIL` logger is clamped to `WARNING` so raw EXIF bytes never leak into logs; API responses set `Cache-Control: no-store`.
- **Strict validation:** File extension, magic bytes, Pillow allowlist (`_SAFE_OPEN_FORMATS`), pre-decode dimension/pixel decompression-bomb checks (`9 MP` / `6000 px` on `render`).
- **Metadata stripping:** All output PNG/JPEG/WebP files strip EXIF, ICC profiles, comments, and text chunks.
- **Browser hardening:** `script-src 'self'` CSP, zero inline `<script>` / `on*=` handlers, OWASP formula-injection-safe CSV exports, Jinja autoescaping, and strict data-URI allowlisting for printable reports.

---

## Deploying to Render

1. Push this repository to GitHub (ensure `data/samples/`, `data/precomputed/`, `data/metadata/`, and `static/` are committed; `data/raw/` is ignored).
2. In Render, choose **New → Blueprint** and connect the repository (`render.yaml`).
3. Render executes:
   - **Build command:** `pip install -r requirements.txt`
   - **Start command:** `gunicorn --config gunicorn.conf.py wsgi:app`
   - **Health check:** `/api/health`
   - **Python version:** pinned to `3.12` via `.python-version`
4. Keep **1 Gunicorn worker** (`DIMENLAB_WORKERS=1`) because `ComputeSlot`, `RateLimiter`, and `BoundedCache` live in process memory. See [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) for troubleshooting and optional UMAP/Docker notes.

---

## Known Limitations

- Free-tier Render deployment sleeps after ~15 minutes idle (cold start takes roughly a minute).
- Docker image (`Dockerfile`) and Linux Gunicorn startup have **not** been executed locally on this Windows host (Docker Desktop daemon and WSL were unavailable); GitHub Actions CI runs `gunicorn --check-config` and a live Linux Gunicorn smoke test on push/dispatch.
- Uses a deterministic **7,000-image** stratified Fashion-MNIST sample (5,000 train / 2,000 test), not the full 70,000 images.
- `umap-learn` and `pillow-heif` are optional dependencies not installed in the lightweight `render` build.
- Browser verification was performed in automated headless Chromium (`320 px`–`1920 px`, dark/light themes, 0 console errors); physical phones, Safari/Firefox, and screen readers have not been manually tested.

---

## Future Improvements

- Asynchronous job queue (Redis/worker) to support multiple concurrent users safely.
- Automated Playwright end-to-end visual checks inside GitHub Actions.
- Additional manifold metrics (continuity, local stress) and optional WebAssembly previews.

---

## Author

**Nithin Thokkala**
- Live App: <https://dimenlab.onrender.com/>
- GitHub: <https://github.com/Nithin10180>
- LinkedIn: <https://www.linkedin.com/in/nithin-thokkala>

Dataset credits and bundled sample image provenance: [DATASET_CREDITS.md](DATASET_CREDITS.md).
