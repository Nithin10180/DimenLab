# Deployment

**CI smoke test (v2.0.0).** `.github/workflows/tests.yml` supports `workflow_dispatch`, runs `python -m pytest -ra -vv --tb=short`, executes `gunicorn --check-config --config gunicorn.conf.py wsgi:app`, and runs a live Linux Gunicorn smoke test probing `/api/health`, `/`, `/image-compression`, `/pca`, `/learn`, `/api/images/samples`, and `/does-not-exist` (404).

**Live deployment (verified 2026-12-22):** <https://dimenlab.onrender.com/> — `GET /api/health` returned `200 OK` (`version: "3.0.0"`, `profile: "render"`, `fashion_sample_available: true`, `umap_available: false`, `compute_busy: false`); `/`, `/image-restoration`, `/image-compression`, and `/api/restore/capabilities` all returned `200 OK` (`onnxruntime_installed: false` on the lightweight Render build). Docker Desktop / WSL remain unavailable on the local Windows 11 development host, so `Dockerfile` itself has not been built locally.

## 1. Render (primary)

DimenLab is one Flask web service. It needs no database, no disk, no API key and no outbound network access.

### What `render.yaml` does

```yaml
services:
  - type: web
    name: dimenlab
    runtime: python
    plan: free
    buildCommand: pip install -r requirements.txt
    startCommand: gunicorn --config gunicorn.conf.py wsgi:app
    healthCheckPath: /api/health
    autoDeployTrigger: commit
    envVars: [DIMENLAB_ENV=production, DIMENLAB_PROFILE=render, DIMENLAB_TRUST_PROXY=true, DIMENLAB_CPU_THREADS=1]
```

Checked against Render's Blueprint YAML reference on 2026-12-11: `type: web`, `runtime: python`, `plan: free`, `buildCommand`, `startCommand`, `healthCheckPath`
(must begin with `/`) and `envVars` are valid fields; `autoDeploy` is deprecated in favour of `autoDeployTrigger` (`commit`, `checksPass`, `off`).

**Python version.** Render's documentation says a new service otherwise defaults to the newest Python (3.14.10 for services created on or after 2026-11-03), which
this project has not been tested with. Render reads `.python-version` from the repository root, and a partial version such as `3.12` selects the latest 3.12 patch release.
The file `.python-version` in this repository contains `3.12`. If you instead set the `PYTHON_VERSION` environment variable it must be a full `x.y.z` and it overrides the file.

### Steps

1. Create a new GitHub repository and push this project. `data/raw/` is git-ignored; `data/samples`, `data/precomputed` and `data/metadata` must be committed (about 9 MB in total).
2. In the Render dashboard choose **New, then Blueprint**, connect the repository, and apply. Render reads `render.yaml`.
3. Wait for the build to finish. `healthCheckPath: /api/health` tells Render which URL to check. From Render's health-check page (read 2026-12-14): a `2xx` or `3xx` response is healthy, `4xx` or `5xx` is unhealthy, an HTTP check must answer within five seconds, and a new deploy is cancelled if its instances do not all pass within 15 minutes. That page does not say how many failed checks make Render restart a running instance. `/api/health` does no computation, takes no rate-limit slot and is not logged, so a t-SNE run in another thread does not make it fail (measured here under gunicorn with the `render` profile: 14 checks during a 1-second Fashion-MNIST t-SNE at 500 samples, all `200`, slowest 4.3 ms; a slower CPU will lengthen the run, which I did not test). Open the service URL that Render shows you (this project does not know it).
4. Check it: `GET /api/health` returns `"status": "ok"` with `"fashion_sample_available": true`; open `/pca` and press Run analysis.
5. Do not mark the deployment as working until step 4 passes.

### What to expect on the free plan

From Render's free-instance documentation (read 2026-12-11): a free web service spins down after 15 minutes without inbound traffic and takes about a minute to start
again on the next request; each workspace gets 750 free instance hours a month; the filesystem is ephemeral; one instance only. DimenLab writes nothing to disk,
so ephemeral storage is not a problem, but **the first visit after idle will be slow**. Plan for that before a demo or an interview: open the site a minute early.

Render also says it "might restart a Free web service at any time", which empties DimenLab's in-memory result cache; nothing else is lost. Free web services have no shell access, so the deploy logs are your only window into a problem.

**Memory.** Render's free-instance page and free-plan page (both re-read 2026-12-14) do not state the RAM of a free web service, so check your plan in the dashboard; I have not verified it. Measured here under gunicorn with the `render`
profile: about 183 MB resident (master plus worker summed, which double-counts shared pages) when idle and about 253 MB after a Fashion-MNIST PCA at 2,000 samples, a
t-SNE at 500 samples, a comparison and a reconstruction. If your instance is killed for memory, lower the caps (below) rather than adding workers.

### Environment variables

Nothing here is a secret. None are required beyond the four in `render.yaml`.

| Variable | Default | Meaning |
|---|---|---|
| `DIMENLAB_ENV` | `production` | `development` is the only value that can enable debug. |
| `DIMENLAB_DEBUG` | off | Honoured only when `DIMENLAB_ENV=development`. |
| `DIMENLAB_PROFILE` | `render` | `render` (small caps) or `local` (larger caps). |
| `DIMENLAB_TRUST_PROXY` | `false` | Set `true` behind Render, so the rate limiter sees the client IP from `X-Forwarded-For`. Leave `false` when there is no proxy. |
| `DIMENLAB_CPU_THREADS` | `1` | BLAS/OpenMP threads per computation. |
| `DIMENLAB_MAX_PCA_SAMPLES` / `_MAX_PCA_COMPONENTS` | 2000 / 200 | Per-request caps. |
| `DIMENLAB_MAX_TSNE_SAMPLES` / `_MAX_TSNE_ITER` / `_DEFAULT_TSNE_ITER` | 500 / 750 / 500 | t-SNE caps. Iterations cannot be set below 300. |
| `DIMENLAB_MAX_UMAP_SAMPLES` / `_MAX_COMPARE_SAMPLES` | 1000 / 500 | UMAP and comparison caps. |
| `DIMENLAB_MAX_UPLOAD_BYTES` / `_ROWS` / `_FEATURES` | 2 MiB / 2000 / 1000 | Custom CSV limits. |
| `DIMENLAB_MAX_PCA_EXPORT_CELLS` | 400000 | Max cells for streaming `POST /api/export/pca_full_csv` (4,000,000 on `local`). |
| `DIMENLAB_MAX_IMAGE_UPLOAD_BYTES` / `_DIMENSION` | 4 MiB / 512 | Image Compression Studio upload & longest-side resize caps (15 MiB / 1024 on `local`). |
| `DIMENLAB_MAX_IMAGE_PIXELS` / `_RAW_DIM` / `_SVD_RANK` | 9M / 6000 / 512 | Pre-decode decompression-bomb and SVD rank caps (`4K` UHD safe on `render`; 40M / 16384 / 1024 on `local`). |
| `DIMENLAB_MAX_GALLERY_RANKS` / `_PREVIEW_DIM` | 8 / 220 | Multi-rank gallery cap and bounded thumbnail size (8 / 260 on `local`). |
| `DIMENLAB_MAX_RESTORE_DIMENSION` | 1024 | Longest working side for Image Restoration Studio (2048 on `local`); warns explicitly if resized. |
| `DIMENLAB_MAX_OUTPUT_PIXELS` | 4000000 | Max output pixels for upscaling (16,000,000 on `local`). |
| `DIMENLAB_MAX_RESTORE_ITERATIONS` | 30 | Max Richardson-Lucy iterations (60 on `local`). |
| `DIMENLAB_MAX_BATCH_IMAGES` | 8 | Max sequential images per browser batch run (24 on `local`). |
| `DIMENLAB_MAX_PROCESSING_SECONDS` | 25 | Per-request restoration wall-clock guard (60 on `local`). |
| `DIMENLAB_CACHE_MAX_ENTRIES` | 16 | In-memory result cache size. |
| `DIMENLAB_RATE_LIMIT_PER_MINUTE` | 30 | Heavy endpoints per client per minute (light endpoints have their own, higher limit). |
| `DIMENLAB_LOG_LEVEL` | `INFO` | |
| `PORT` | `10000` | Port gunicorn binds, on `0.0.0.0`. Render's web-services page (read 2026-12-14) says every web service must bind to a port on host `0.0.0.0`, that the default value of `PORT` is `10000`, and that ports 18012, 18013 and 19099 are reserved. `gunicorn.conf.py` follows all three. |
| `DIMENLAB_WORKERS` / `DIMENLAB_THREADS` | 1 / 4 | Keep workers at 1: the compute guard, cache and rate limiter are per process. |

### Why a single worker

The "one heavy computation at a time" guard, the result cache and the rate limiter live in process memory. Two workers would double memory use and give each its own limits.
Threads keep pages and health checks responsive while a computation runs; a second simultaneous computation gets a friendly HTTP 503.

### Enabling UMAP on a deployment

Add `-r requirements-optional.txt` to the build command (`pip install -r requirements.txt -r requirements-optional.txt`). It installs `umap-learn`, which brings numba and
llvmlite (a large install) and compiles on its first call, so the first UMAP run after a restart is slow. Not benchmarked on any host.

### Enabling Optional Local AI Restoration (`Restore Clarity: AI`)

Render builds stay lightweight and do **not** install `onnxruntime` or bundle ONNX weights. Locally, install `pip install -r requirements-ai.txt` and place `deblurring_nafnet_2025may.onnx` (MIT) and optionally `realesr-general-x4v3.onnx` (BSD-3-Clause) inside git-ignored `models/` (or point `DIMENLAB_AI_MODELS_DIR` to another directory). Without them, `POST /api/restore/clarity` (`mode: "ai"`) cleanly returns HTTP `501` while `Natural`, `Balanced`, and `Strong` run purely on NumPy/SciPy.

### Troubleshooting

| Symptom | Likely cause |
|---|---|
| Build fails importing numpy/scikit-learn | The service picked a Python version the pinned wheels do not support. Check `.python-version`. |
| Service restarts or is killed under load | Out of memory. Lower `DIMENLAB_MAX_*` caps. |
| Every visitor gets HTTP 429 quickly | `DIMENLAB_TRUST_PROXY` is not `true`, so all visitors share the proxy's IP. |
| HTTP 503 "busy" | Another computation is running. This is by design; retry. |
| Page loads but plots are empty | Open the browser console. Plotly is served from `/static/vendor/plotly/`; check that the static files deployed. |

## 2. Docker (untested here)

```bash
docker build -t dimenlab .
docker run --rm -p 10000:10000 dimenlab          # open http://127.0.0.1:10000
```

The image uses `python:3.12-slim`, installs `requirements.txt`, runs as an unprivileged user and has a `HEALTHCHECK` on `/api/health`. `.dockerignore` excludes tests, docs,
`data/raw` and the virtual environment. **This Dockerfile was written without being built**, because no Docker daemon was available. Build it before relying on it,
and check the image size and start-up time yourself.

## 3. Hugging Face Spaces (outline, not run)

A Docker Space can use this Dockerfile. Spaces expect the app on a specific port; check the current Spaces documentation for the required README front matter
(`sdk: docker` and `app_port`) and set `PORT` to match, for example `docker run -e PORT=7860`. Spaces sleep when idle and have their own memory limits; use the
`render` profile and verify the caps.

## 4. AWS EC2 (outline, not run)

On an Ubuntu instance: install Python 3.12 and git, clone the repository, create a virtual environment, `pip install -r requirements.txt`, and run gunicorn as a systemd
service (`ExecStart=/path/to/.venv/bin/gunicorn --config gunicorn.conf.py wsgi:app`, with `PORT` set). Put nginx or a load balancer in front for TLS, set
`DIMENLAB_TRUST_PROXY=true` only if that proxy sets `X-Forwarded-For`, and open only ports 80 and 443 in the security group. With more memory you can use
`DIMENLAB_PROFILE=local`; the bundled 5,000-image Fashion-MNIST sample is still the ceiling unless you rebuild it with `scripts/prepare_data.py` and change the sampling.

## 5. Vercel front end plus Render back end: not recommended

The Flask app serves its own pages, scripts and API from one origin, and the Content-Security-Policy is `connect-src 'self'`. Splitting the front end onto Vercel would
need cross-origin (CORS) support and a different CSP, neither of which exists in this project. Deploy it as the single Render service above.
