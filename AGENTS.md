# AGENTS.md: working on DimenLab

Read this before changing code. It is short on purpose; the rules at the top are the ones that break the project if ignored.

## Non-negotiable rules

1. **Never fake a number.** t-SNE and UMAP have no explained variance, no reconstruction MSE and no classification accuracy. Those fields are `None`/absent
   and listed under `not_applicable`; the UI shows "N/A", never 0. Do not add a "t-SNE accuracy".
2. **Reconstruction MSE is measured in the original feature units and is never clipped.** `services/metrics.reconstruction_mse` takes the raw reconstruction.
   Clipping to [0, 1] before the error would hide real error. In-sample and held-out values are always labelled.
3. **Say which solver ran.** PCA reports `svd_solver_used` (what scikit-learn resolved `auto` to). Randomized SVD is approximate and the response says so.
4. **Precomputed demos are labelled "Precomputed demo"** with date and library versions; live results say "Live result". Regenerate demos with
   `python scripts/precompute_demos.py`; never edit `data/precomputed/*.json` by hand.
5. **t-SNE needs at least 300 iterations** (`config.MIN_TSNE_ITER`). scikit-learn skips its optimisation phase at 250 or fewer and returns a sentinel KL of 1.8e308.
   Use `max_iter`, not the removed `n_iter`.
6. **Uploads are never stored, cached or logged.** `InMemoryRequest` (`app.py`) routes multipart uploads straight into `io.BytesIO()` instead of Werkzeug's 500 KB `SpooledTemporaryFile`. Process in memory, discard. No `pickle`/`joblib.load`/`np.load(allow_pickle=True)` on anything user-controlled.
   CSV exports go through `utils.serialization.safe_csv_cell` (formula injection). Custom-upload results are never cached.
7. **No inline scripts or event-handler attributes.** The CSP is `script-src 'self'`. Build DOM with the `h()` helper (never `innerHTML` with data);
   use `esc()` for strings handed to Plotly. No CDN: Plotly and fonts are vendored under `static/`.
8. **No stack traces to clients, no Flask debug in production, no hard-coded secrets, no analytics, no external services.**
9. **Do not write results, screenshots, URLs or emails you have not produced.** Do not claim tests pass or a deployment worked unless you ran it and saw it.

## Commands

```bash
python -m venv .venv && source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
python -m pytest                                          # whole suite (UMAP tests skip unless umap-learn is installed)
flask --app wsgi run -p 5055                              # dev server (restart after template/Python edits; static files are read fresh)
gunicorn --config gunicorn.conf.py wsgi:app               # production entry point
python scripts/benchmark.py --quick                       # real measurements -> benchmarks/ (docs/BENCHMARKS.md only on a full run)
python scripts/precompute_demos.py                        # regenerate data/precomputed/*
python scripts/prepare_data.py                            # rebuild the bundled Fashion-MNIST sample from the official files (downloads ~30 MB)
```

## Layout

| Path | Purpose |
|---|---|
| `app.py`, `wsgi.py`, `config.py` | App factory, WSGI entry, environment-driven limits (`render` and `local` profiles) |
| `routes/` | Thin Flask blueprints: `pages.py` (HTML, 16 routes incl. grouped Image Studio & Experiments), `api.py` (JSON, compression, restoration, ZIP & streaming PCA exports), `uploads.py` (multipart CSV). No algorithm code here. |
| `services/` | All computation: `datasets`, `preprocessing`, `pca_service`, `tsne_service`, `umap_service`, `comparison`, `reconstruction`, `image_compression`, `image_studio_ext`, `image_restoration`, `ai_restoration` (optional ONNX CPU), `interpretation`, `metrics`, `exports`, `demos` |
| `utils/` | `errors` (typed errors), `validators`, `serialization` (JSON/CSV safety), `limits` (compute slot, rate limiter), `cache`, `image_utils`, `download_zip` (safe in-memory ZIP), `compression` |
| `templates/`, `static/js`, `static/css` | Jinja2 pages (collapsible `<details class="nav-group">` sidebar), ES modules (`app.js`, `downloads.js` universal download/client-ZIP system, `image_restoration.js`, `experiments.js`), CSS. |
| `data/samples`, `data/precomputed`, `data/metadata` | Committed: 7,000-image Fashion-MNIST sample, offline demo results, provenance. `data/raw/` is git-ignored. |
| `tests/` | Pytest. Deterministic, no network, no full-dataset download. |

## Conventions

- API responses use the envelope `{success, data, metadata, warnings, error}`. Raise typed errors from `utils.errors` (`ValidationError` with `field=` and `code=`);
  the route layer turns them into 4xx/5xx JSON. Validation failures are 422, busy 503, rate limit 429, optional dependency missing 501.
- Heavy work runs inside `ComputeSlot` (one computation at a time, BLAS threads limited). Do not bypass it; do not add workers without moving that state out of process.
- New parameters: parse and bound them in the service's `parse_*_params`, expose limits through `Config.public_limits()` so the UI sliders match the server.
- A UI change needs a look in a real browser (dark and light, 390 px and 1440 px). See `docs/FRONTEND_CHECKLIST.md`. Tests cannot see layout.
- When a test fails, work out whether the test or the code is wrong before editing either. Two bugs in this project (the t-SNE sentinel KL and the dead theme toggle on About)
  were found by exercising behaviour, not by reading code.
- Keep dependencies pinned in `requirements*.txt` (`Pillow==13.0.0` is core for image decoding/resizing; `PIL` logger stays clamped to `WARNING` in `app.py` so EXIF tags are never logged). `render` image limits default to `9_000_000` px / `6000` raw dim (`4K` UHD safe within ~340 MB peak RSS on Windows benchmarks), and restoration limits default to `max_restore_dimension=1024`, `max_output_pixels=4_000_000`, `max_restore_iterations=30`, `max_batch_images=8`, `max_processing_seconds=25`. Optional local AI (`onnxruntime` only) lives strictly in `requirements-ai.txt`, and model weights stay in git-ignored `models/`. Do NOT add PyTorch, TensorFlow, OpenCV, or `onnxruntime` to `requirements.txt`. UMAP stays optional and must never be imported at start-up (`tests/test_infrastructure.py` enforces this).
