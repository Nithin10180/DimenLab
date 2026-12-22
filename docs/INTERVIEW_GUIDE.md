# Interview guide: DimenLab

Use this to talk about the project accurately. Every number below comes from a file in this repository or from a test/benchmark run described in it. If a question goes
beyond what is written here, say you would check, rather than guess.

## Before you use any of this

1. **Read the code you will be asked about.** If you cannot explain a part, leave it off your resume. Start here, in this order: `services/pca_service.py`, `services/metrics.py`,
   `services/tsne_service.py`, `utils/limits.py`, `routes/api.py`, `tests/test_numerics.py`, `tests/test_upload.py`. About three hours, with the app open beside you.
2. **Be upfront about how it was built.** This project was built with an AI coding assistant (Claude Code). If asked, say so plainly, then show that you understand it: the ideas, the
   trade-offs, the bugs below. "I directed it and I can explain every file I put on my resume" is a strong answer. Claiming you typed every line is a bad one.
3. **Live deployment status.** DimenLab v3.0.0 is live on Render at <https://dimenlab.onrender.com/> (free tier — cold start takes ~1 min after ~15 min idle, so open it a minute before an interview). Do not quote local benchmark numbers as guaranteed Render production performance; they were measured separately.
4. **Know the gaps** (last section) before an interviewer finds them.

## 30-second introduction

"DimenLab is a web app I built to see what dimensionality reduction really does to data. It runs real scikit-learn PCA and t-SNE on Fashion-MNIST, a few classic datasets or your own CSV, and
reports each method's own metrics instead of one fake scoreboard: explained variance and reconstruction error for PCA, trustworthiness and KL divergence for t-SNE. It grew out of my academic project
where I reduced Fashion-MNIST from 784 features to 120 with PCA. It is Flask on the back end, vanilla JavaScript and Plotly in the browser, with 193 automated tests."

## Two-minute explanation

"Dimensionality reduction squeezes many features into a few so you can look at the data or compress it. My college project used PCA to go from 784 pixel features to 120 on Fashion-MNIST, then measured
reconstruction error and plotted the ten classes with t-SNE.

I turned that into an interactive app (v1.1.0). There is a PCA lab, a t-SNE lab, an optional UMAP lab, a side-by-side comparison, a Fashion-MNIST image reconstruction lab, a **Live Image Compression Studio** where visitors upload any photo for exact truncated SVD compression (or test the 28×28 Fashion-MNIST PCA model), and a page where you upload your own CSV — plus streaming full-component PCA exports (e.g. all 120 PCs, not just 2D/3D plot coordinates).

The part I care most about is honesty in the numbers. PCA is a linear model, so it has explained variance and a reconstruction error. t-SNE has neither; it has no mapping back, so the app shows N/A rather than inventing an
accuracy. Reconstruction error is never clipped, and I label whether it was measured on the data the model was fitted on or on held-out images. In the precomputed demo, 120 components keep 93.1 % of the variance on a 2,000-image sample,
with a reconstruction MSE of 0.0060 in-sample and 0.0074 held-out.

On the engineering side: services hold all the computation, the routes are thin, one heavy computation runs at a time so a small server is not overwhelmed, uploads are processed in memory and never stored, and CSV exports are protected
against spreadsheet formula injection. I wrote tests that compare my PCA results to scikit-learn directly, and I injected bugs on purpose to check the tests catch them. Testing also found a real bug: scikit-learn's t-SNE silently returns a
meaningless KL divergence of 1.8e308 if you ask for 250 iterations or fewer, so the app enforces a 300-iteration minimum."

## Questions and answers

### The project and its honesty

**1. What was the original project and what did you add?**
The original: Fashion-MNIST, 784 features, PCA to 120 components, reconstruction MSE, and a t-SNE plot of 10 classes. Added later: the web app, seven other datasets (four real-world, three synthetic), the comparison and reconstruction labs, custom CSV upload, optional
UMAP, exports, tests and benchmarks. UMAP and anything beyond PCA and t-SNE were not in the original project, and the About page says so.

**2. Why did you build it?**
To understand the methods well enough to explain their limits, not just run them. A notebook shows one plot; an app lets you change the seed, the perplexity or the number of components and see what is stable and what is not.

**3. Does it use all 70,000 Fashion-MNIST images?**
No. The official dataset has 70,000. The app bundles a class-balanced sample of 7,000: 5,000 from the training set (used to fit PCA) and 2,000 from the test set (held out). Live runs are capped further (2,000 samples for PCA and 500 for t-SNE on the default profile).
The dashboard shows the official size and the bundled size separately, so it never overstates.

**4. What can't it do?**
No GPU, no huge datasets, no saved experiments or user accounts, and it has not been deployed yet. It does not prove that a method is "better"; it shows each method's own measurements.

### PCA

**5. Explain PCA in a minute.**
Centre the data, find the directions of greatest variance (the eigenvectors of the covariance matrix, found with an SVD), and project onto the first k. Each component is a direction in feature space; explained variance ratio says how much of the total variance
that direction carries. It is linear and deterministic (apart from the randomized solver), and it can be inverted approximately, which is what makes reconstruction error meaningful.

**6. How do you choose the number of components?**
It depends on the goal. For visualisation you take 2 or 3. For compression you pick a variance target; on my 2,000-image Fashion sample 90 %, 95 % and 99 % of the variance need 77, 163 and 390 components. The PCA page computes those counts for you.
A scree plot also shows where extra components stop paying off.

**7. What does "784 to 120" mean in numbers?**
120 of 784 features kept, a reduction of (1 - 120/784) x 100 = 84.69 %. On the demo sample those 120 components retain 93.10 % of the variance.

**8. What is reconstruction error and why report in-sample and held-out separately?**
Project to k components, map back, and average the squared difference per pixel (MSE). In-sample error is measured on the data the PCA was fitted on, so it is optimistic. Held-out error uses images the model never saw. In the demo: 0.006014 in-sample and 0.007360 held-out.
The gap is the honest cost of generalising.

**9. Why is the MSE not clipped?**
Reconstructions can fall outside [0, 1] for pixel data. Clipping them first would quietly reduce the error and make the model look better than it is. The app measures the raw reconstruction.

**10. Why standardise before PCA, and what are the consequences?**
Without scaling, features with large numeric ranges dominate the components. On tabular data the app standardises by default; on pixel images it does not (all pixels share a scale). The consequence I disclose: reconstruction MSE is reported in the original units, so on
standardised Wine it is dominated by the proline column. Explained variance, which is computed on the scaled data, is the scale-free number to compare across datasets.

**11. What is the randomized SVD issue you found?**
Asking for 120 components of a 2,000 x 784 matrix makes scikit-learn's `auto` choose the randomized solver, which is approximate. My live run showed 93.05 % explained variance and the precomputed demo, which fitted all components exactly, showed 93.10 %, same data and seed.
I traced it to the solver, made the API report which solver actually ran (not just "auto"), added a note when it is the approximate one, and made the page default match the demo. A test pins this behaviour.

### t-SNE, UMAP and metrics

**12. How does t-SNE work, and what do perplexity and KL divergence mean?**
t-SNE turns pairwise distances into neighbour probabilities in the original space, does the same in 2D with a heavy-tailed distribution, and moves points to minimise the KL divergence between the two. Perplexity roughly sets how many neighbours each point "cares about" (it must be below the sample count).
The KL value is only comparable between runs on the same data with the same settings.

**13. Why does t-SNE show N/A for explained variance and reconstruction error?**
It is non-parametric: it learns positions for the points it saw, with no mapping from the 2D map back to pixels and no component structure. Any such number would be invented. The same goes for classification accuracy, which t-SNE does not produce.

**14. What do trustworthiness and silhouette measure here?**
Trustworthiness (0 to 1) checks whether points that are neighbours in the 2D map were also neighbours in the original space; it penalises false neighbours. Silhouette here uses the known class labels and measures how separated those classes look in the plot. Neither is accuracy.
On a 500-sample Fashion run in the benchmark: t-SNE trustworthiness 0.987, PCA 0.921; silhouette 0.157 for t-SNE and -0.051 for PCA.

**15. Can I trust the distances and cluster sizes in a t-SNE plot?**
No. Local neighbourhoods are meaningful; the gaps between clusters and their sizes are not. The Learn page and the comparison lab say so. Different seeds and perplexities give different pictures.

**16. UMAP vs t-SNE?**
Both are non-linear neighbour-embedding methods. UMAP is usually faster at scale and tends to keep more global structure, but "tends to" is not a guarantee. In DimenLab UMAP is optional because it pulls in numba; I did not benchmark it, because its first call includes compilation and would mislead.
I checked that it runs end to end in a separate environment (200 tests pass there).

**17. What was the t-SNE "250 iterations" bug?**
While testing the UI's lowest slider value I got `kl_divergence = 1.797e308` from the API. scikit-learn spends the first 250 iterations on an "early exaggeration" phase; with 250 or fewer it skips the optimisation phase and leaves a sentinel. At 251 it was 1.48 and at 300, 0.25 on my sample.
Fix: a 300-iteration floor everywhere (server config, API validation, UI slider), plus a helper that turns any non-finite KL into "not available", plus a regression test. Also, `n_iter` was renamed `max_iter` in scikit-learn, and a test asserts the new name.

### Engineering

**18. Describe the architecture.**
Flask app factory with three blueprints (pages, JSON API, uploads). Routes only parse requests and shape responses. All computation sits in `services/` (preprocessing, PCA, t-SNE, UMAP, comparison, reconstruction, metrics, exports). `utils/` holds typed errors, validators and the guards.
The front end is plain ES modules plus Plotly.js, vendored so there is no CDN.

**19. How do you stop a small server falling over?**
A `ComputeSlot` allows one heavy computation at a time and limits BLAS threads; a second request gets HTTP 503 with a clear message instead of queueing. There are per-client rate limits, caps on samples, iterations and upload size, and a bounded LRU cache of results. I tested the busy path with a thread
that holds the slot.

**20. Why one gunicorn worker?**
The slot, cache and rate limiter live in process memory. Two workers would double memory use and give each its own limits. Threads keep pages and the health check responsive. Moving that state out of process would be the first step to scale.

**21. How does the rate limiter behave behind a proxy?**
With `DIMENLAB_TRUST_PROXY=true` it keys on the address the proxy appended to `X-Forwarded-For`. I tested under gunicorn: 30 requests allowed, the rest got 429 with `Retry-After`, a different client was unaffected, and rotating a spoofed first header value did not evade the limit.

**22. How do you handle untrusted uploads?**
Extension and content checks (executables, archives and pickles are refused), size, row and column limits, strict parsing, processing in memory only, never stored, cached or logged. The CSV I export is passed through a function that prefixes cells starting with `=`, `+`, `-`, `@`, tab or carriage return so a label like `=cmd|...`
cannot run as a spreadsheet formula. Tests cover each rejection and the injection case, and one test checks that no file appears on disk and that the data does not appear in the logs.

**23. What does the Content-Security-Policy do here?**
`script-src 'self'` means only scripts served from the app run. There are no inline scripts or `onclick` attributes anywhere, and Plotly and fonts are vendored. A test scans every page for inline scripts and event handlers. The browser did catch a stray inline `onsubmit` during development, which I removed.

**24. How did you test it?**
193 tests plus one skipped (the UMAP tests skip unless `umap-learn` is installed; with it, 200 pass). They check my PCA against scikit-learn run directly, in-sample MSE against the sum of discarded eigenvalues, API validation, upload security, exports, limits and configuration. They are deterministic and need
no network. Then I checked the checks: I injected five bugs one at a time (disabling formula-injection protection, lowering the t-SNE floor, clipping the MSE, removing the binary-file check, reporting MSE in the wrong units) and each was caught.

**25. What bugs did testing and browser checks find?**
The t-SNE sentinel (Q17); the randomized-solver difference (Q11); a theme toggle and mobile menu that did nothing on the About and 404 pages because the shared script was only loaded by pages that had their own script, so I now load it from the base template and test that every page includes it exactly once;
and umap-learn 0.6 warning that its default layout will change, so I pin the behaviour I tested. Several of my first test failures were wrong test assumptions (for example, tabular data is standardised by default), and I fixed the tests, not the code.

**26. How fast is it and how much memory does it use?**
Measured on a 2-CPU Linux sandbox (see `docs/BENCHMARKS.md`): a Fashion-MNIST PCA with 120 components on 2,000 samples takes a median 0.23 s; a t-SNE on 500 samples with 500 iterations takes about 0.64 s. Under gunicorn the process used about 183 MB when idle and about 253 MB after the heaviest typical
requests (an upper bound, since shared memory is counted twice). These are not Render numbers.

**27. Why vanilla JavaScript instead of React?**
There is no build step, the CSP stays strict, and the bundle is small. The interface is a set of forms and plots, not a complex shared state. I do work in React elsewhere; here the simpler tool fit. If the app grew into one with a lot of cross-page state, I would reconsider.

**28. Why precomputed demos as well as live runs?**
The first view should be instant and reproducible. The demos are real scikit-learn output computed ahead of time by a script, labelled "Precomputed demo" with date and library versions, and the live result is labelled "Live result". With defaults, a live PCA run reproduces the demo's numbers exactly.

**29. What happens with 100 simultaneous users?**
One computation runs at a time and others get a 503 asking them to retry; pages and cached results still serve. That is protection, not scale. To scale I would move the computation to a job queue with separate workers and shared cache.

**30. How would you deploy it and what would worry you?**
A single Render web service from `render.yaml`. I would worry about the free plan's cold start after idle (about a minute, from Render's docs), memory limits, and that `PORT` and the health check behave as expected on the first deploy. I have written and checked the config against Render's docs but have not deployed it.

### Reflection

**31. What was the hardest part?**
Keeping the metrics honest across very different methods. It is tempting to put every metric in one table; the work was deciding what each method can legitimately report and making the interface and the API refuse to invent the rest.

**32. What would you do next?**
Automated browser tests in CI (I did the browser checks by script, once), a verified deployment, larger samples with out-of-process computation, and more neighbourhood metrics such as continuity.

## Resume bullets (only features that exist and were run)

- Built **DimenLab (v3.0.0)**, a zero-database, zero-external-AI Python / Flask / NumPy / SciPy / scikit-learn / Pillow / Plotly.js web studio featuring PCA, t-SNE, optional UMAP, **Image Compression Studio** (truncated SVD + Auto Rank Advisor, single-SVD multi-rank gallery, fair `28×28` PCA vs SVD comparison, JPEG/WebP target file-size search, utilities), and **Image Restoration Studio** (FFT Wiener & Richardson-Lucy deconvolution, Bilateral & NLM denoising, rule-based Auto Enhance, tiled YCbCr CLAHE, old photo/document DLT perspective cleanup, Bicubic/Lanczos upscaling, sequential batch processing, and a full-reference synthetic degradation lab).
- Engineered a **Universal Download System** with pure-JS CRC32 client-side ZIP assembly (`Download All (ZIP)`), exact-resolution outputs (`PNG/JPEG/WebP/CSV/JSON/NPZ/ZIP/HTML/PDF`), side-by-side canvas comparison PNGs, and safe server-side `POST /api/export/zip` (MIME allowlisting + traversal blocking).
- Enforced strict privacy & scientific honesty: custom `InMemoryRequest` (`io.BytesIO`, zero Werkzeug disk spooling even >550 KB), `PIL` logger clamped to `WARNING`, metadata stripping, CSP `script-src 'self'`, OWASP formula-safe CSVs, `ComputeSlot` concurrency guard (`503 busy`), **no** fake PSNR/SSIM against blurry user uploads, and honest flagging of low-regularization Wiener Gibbs ringing tradeoffs.
- Verified with **312 passed, 1 skipped pytest tests** (optional UMAP), isolated Windows 11 memory benchmarks (all `render` restoration workloads `< 6 s` and `< 400 MB` peak RSS, zero leak across sequential batches), and live browser QA (`1440 px`, `375 px`, `320 px`, Light & Dark, `0` console errors, `0` failed requests).
- **Restore Clarity real-photo insight:** Adding subject-masked blind Gaussian Wiener (`5×5` anti-halo envelope + two-scale detail recovery) and disabling gray-world WB on high-saturation scenes (`>= 0.42`) preserved golden bokeh and colors where naive global `Auto Enhance` failed; optional local ONNX `NAFNet` (MIT) blended `65/35` with classical Wiener beat both pure `Real-ESRGAN` and stacked `NAFNet + Real-ESRGAN` (which produced vector-like cartoon outlines) under 100% zoom visual inspection.

- **Live Demo:** <https://dimenlab.onrender.com/> *(deployed on Render, verified 2026-12-22: `/api/health` `200 OK`, `version: 3.0.0`, `profile: render`, `fashion_sample_available: true`)*

## v2.0.0 Technical Q&A Highlights

- **Why did Werkzeug break the "never written to disk" promise?** Its `default_stream_factory` uses `SpooledTemporaryFile(max_size=500 KB)`. Subclassing `flask.wrappers.Request` (`InMemoryRequest._get_file_stream` returning `io.BytesIO()`) with `MAX_CONTENT_LENGTH` bounds eliminated disk spooling completely — proven with a >550 KB PNG + CSV test checking `tmp_path` and stream type.
- **Why not compare PCA `k=50` directly against SVD `r=50`?** Equal numbers are unequal storage budgets: 50 PCA latent floats exclude the shared `157,584`-float (`615.6 KB`) Fashion-MNIST basis, whereas rank-50 SVD on `28×28` needs `50 × (28 + 28 + 1) = 2,850` floats (larger than the `784`-pixel image itself!). Comparing `r=1` SVD (`57` floats) vs `k=57` PCA (`57` latent floats) is honest.
- **Why separate target file-size compression from SVD?** Truncated SVD minimizes Frobenius error of the pixel matrix without entropy coding, so a lossless PNG of a low-rank image is often *larger* than an uploaded JPEG. Target file-size mode uses bounded `O(log 90)` binary search over JPEG/WebP quality `[5, 95]` (plus opt-in proportional downscaling) to hit actual byte budgets.
- **Author:** Nithin Thokkala — <https://github.com/Nithin10180> · <https://www.linkedin.com/in/nithin-thokkala>

## Image Compression Studio: SVD vs PCA vs resolution vs file size

- **PCA** learns shared orthogonal basis vectors across a *dataset* of aligned samples (here 5,000 Fashion-MNIST 28×28 grayscale garments); feeding arbitrary photographs produces distorted results because they lie outside the clothing subspace.
- **SVD** decomposes a *single* image matrix `A` directly per color channel with zero training data and preserves processed `H × W` dimensions.
- **Resolution vs rank**: resizing reduces pixel count `H × W`; rank-`k` truncation keeps the pixel grid fixed and drops smaller singular values.
- **Mathematical vs file-size compression**: a rank-`k` matrix uses `k(H + W + 1)C` scalars (cheaper than `HWC` below the break-even rank `⌊HW / (H + W + 1)⌋`), but storing float32 factors or saving a lossless PNG frequently exceeds a heavily entropy-coded JPEG/WebP upload. DimenLab labels both separately and never claims reduction when a representation is larger.

## Gaps to be upfront about

- Not deployed; the Dockerfile has never been built.
- Browser testing was headless Chromium via scripts, once. No real-device, Safari/Firefox or screen-reader testing; no CI browser tests.
- The live app uses a 7,000-image Fashion-MNIST sample, not the full 70,000.
- Performance numbers come from one 2-CPU sandbox; not load-tested.
- UMAP was verified to run but not benchmarked; it is optional.
- The class colour palette is not fully colour-blind safe for every pair (disclosed on the About page).
- It was built with an AI assistant. Your job in the interview is to show you understand the decisions.
