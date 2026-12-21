# Manual frontend checklist

The pytest suite covers the server. These checks cover what only a browser can show. Run them before a release or after touching
`templates/` or `static/`. Start the app with `flask --app wsgi run -p 5055` (or gunicorn) and open http://127.0.0.1:5055.

**Status column.** "Checked (headless)" means I ran it in headless Chromium (Playwright) during development on 2026-12-10 to 2026-12-12 and saw the stated
result. "Not checked" means nobody has verified it yet: do it yourself and fill in the date. Nothing here has been tried on a real phone, in Safari/Firefox,
or with a screen reader.

## Every page (Dashboard, Datasets, PCA, t-SNE, UMAP, Comparison, Reconstruction, Custom CSV, Learn, About)

| # | Check | Status |
|---|---|---|
| 1 | Page loads with no errors or warnings in the browser console (DevTools, Console). | Checked (headless): all 10 pages, light 1440 px, dark 390 px, light 390 px: none. WebGL "GPU stall" notices appear only on the 3D plot in software-GL headless mode. |
| 2 | No horizontal page scroll at 1440 px and at 390 px wide. | Checked (headless): none (the dataset tab strip scrolls inside itself by design). |
| 3 | Theme button switches dark/light once per click, the choice survives a reload, and no flash of the wrong theme appears on load. | Checked (headless) on About, PCA, the 404 page, Learn and Datasets. A bug found here: About and the 404 page loaded no script, so the toggle and the mobile menu did nothing there. Fixed in `base.html` and covered by a test. Flash-of-wrong-theme not checked. |
| 4 | Keyboard only: Tab reaches every control in a logical order, the focus ring is always visible, Enter/Space activate buttons and radios. | Partly checked (headless): the first four Tab stops show a 2 px solid outline. A full keyboard pass of every page was not done. |
| 5 | Skip link or first Tab stop reaches main content without tabbing through the whole sidebar. | The skip link is the first Tab stop (checked headless); that it moves focus to the main content was not checked. |
| 6 | Zoom the browser to 200 %: nothing is cut off or overlaps. | Not checked |
| 7 | Unknown URL (`/nope`) shows the friendly 404 page, and `/api/nope` returns JSON. | Checked by tests and gunicorn smoke run |

## PCA laboratory

| # | Check | Status |
|---|---|---|
| 8 | Opens with a banner "Precomputed demo" naming the date and library version. | Checked (headless) |
| 9 | Run analysis with defaults: banner becomes "Live result", and the KPIs equal the demo's (93.10 %, MSE 0.006014, held-out 0.007360). | Checked (headless): identical |
| 10 | Plot panel 2D / 3D radio switches between a 2D scatter and a WebGL 3D scatter and back; choosing "2D" under "Plot dimensions computed" and running again disables 3D with an explanation. | Checked (headless) |
| 11 | Legend click hides a class; click a point to see the original image and its known label in the inspector. | Checked (headless) on Comparison and t-SNE; not on PCA specifically |
| 12 | Downloads: embedding CSV, variance CSV, config JSON, metrics JSON/CSV open and contain what their names say. | Server side checked by tests; browser downloads not checked |
| 13 | "Printable report" opens a new tab with a titled report; Print produces a clean A4 PDF; "Close this tab" works. | Report page and PDF generation checked (headless); how the PDF looks was not reviewed page by page |

## t-SNE, UMAP, Comparison

| # | Check | Status |
|---|---|---|
| 14 | t-SNE: demo shows at load; a live 500-sample run replaces it; the KPI cards show KL divergence and trustworthiness and mark explained variance, reconstruction MSE and accuracy as not applicable. | Checked (headless) |
| 15 | t-SNE iterations slider cannot go below 300; perplexity above the sample count shows an inline error. | Slider range 300 to 750 checked (headless); the perplexity error is checked on the Custom CSV page and by server tests |
| 16 | UMAP without `umap-learn`: install notice with the exact command, no console errors. With it installed: a live run works. | Both checked (headless); UMAP 500 Fashion samples ran live |
| 17 | Comparison: Compare runs PCA and t-SNE on the same sample; the legend filter hides a class in both plots; metrics table shows N/A (not zero) for metrics a method does not have. | Checked (headless) |

## Image reconstruction lab

| # | Check | Status |
|---|---|---|
| 18 | Component slider changes the reconstructed image and its error; the gallery shows several component counts side by side. | Checked (headless): k=10 gives 72.09 % explained variance, k=120 gives 92.73 %, and the error figures change accordingly; the gallery shows 9 items. The reconstructed picture itself was not compared pixel by pixel. |
| 19 | Split selector labels results "In-sample" or "Held-out"; held-out error is not lower than in-sample on average. | Labels visible (headless); the error comparison is covered by tests |

## Custom CSV

| # | Check | Status |
|---|---|---|
| 20 | Dropping a `.txt` file or a file over the size limit is refused in the browser with a clear message and no network request. | Checked (headless): 0 requests |
| 21 | A binary file renamed `.csv` is refused by the server with a clear message. | Checked (headless) |
| 22 | A valid CSV shows rows/columns, guesses the label and id columns, lets you pick features, and runs PCA and t-SNE. | Checked (headless) with a 178-row Wine CSV |
| 23 | "Remove file" clears the preview and results. | Checked (headless) |
| 24 | Exported CSV never starts a cell with `=`, `+`, `-`, `@`, tab or carriage return (formula injection). | Checked (headless) and by tests |
| 25 | Nothing is written to disk and nothing from the file appears in the server log. | Checked by tests |

## Learn and About

| # | Check | Status |
|---|---|---|
| 26 | Learn: table of contents highlights the current section while scrolling; the distance-concentration simulation and projection-angle demo respond and are labelled "simulated". | Checked (headless) |
| 27 | About: states what was in the original project and what was added; credits Zalando/Fashion-MNIST; discloses the colour-palette limitations. | Content reviewed |

## Before you publish a screenshot

DimenLab ships no screenshots on purpose. If you add some, take them from your own running copy and say whether they show the precomputed demo or a live run.

## Mobile menu

| # | Check | Status |
|---|---|---|
| 28 | At 390 px the menu button opens the sidebar, Escape closes it and returns focus to the button. | Checked (headless) on About: opens and closes. Focus return not checked. |

## v2.0.0 Browser Verification (2026-12-20, headless Chromium)

Verified live against `http://127.0.0.1:5055` with **0 console errors** and **0 failed HTTP requests** (status >= 400):

- **Dashboard (`/`)**: Hero scatter chart rendered, `"Try Sample Image"` CTA links cleanly to `/image-compression`, dark/light theme toggle verified.
- **Image Compression Studio (`/image-compression`)**:
  - Tab 1 (SVD & PCA Studio): Automatic Rank Advisor (`Balanced` 95% → `k=6`, 95.77% energy), deterministic Result Interpretation + expandable Technical/interview explanation, KPIs, quality & storage tables, spectrum/storage Plotly charts, and metadata-only Local Experiment History entry.
  - Tab 2 (Multi-Rank Gallery): Single SVD (394 ms) generated 8 rank cards (`5, 10, 20, 50, 100, 150, 200, 384`), synchronized slider, and all 5 Plotly charts.
  - Tab 3 (PCA vs SVD 28×28): 5-panel grid, shared error-scale heatmaps, storage overhead table, and matched-budget sweep table.
  - Tab 4 (Target File Size): `50 KB` WebP achieved `48.2 KB` (`q=94`, 9 checks), preview and interpretation rendered.
  - Tab 5 (Image Utilities): JPEG + Grayscale + `50%` resize → exact `256×192` `L`, metadata stripped (`12.3 KB`, `-71.8%`).
- **PCA Lab (`/pca`)**: Live 2,000-sample Fashion-MNIST run rendered 5 Plotly charts + deterministic Result Interpretation card (`93.10%` variance, held-out gap `+0.001345`).
- **Learn (`/learn`)**: Rotated PC1/PC2 PCA explorer toggled cleanly; 6×6 SVD demo stepped `k=1 → 2 → 3` (`MSE 0.03405 → 0.00422 → 0.00006`). **Bug caught & fixed:** the three 6×6 matrices initially overlapped inside `.prose` (`74ch`); switched to fluid `auto-fit` grid (`12 px` clean gap verified via bounding boxes).
- **Responsive horizontal overflow (`/image-compression`, dark & light, sidebar closed, 5 history rows present)**: **Bug caught & fixed:** `history.js` used `table-wrap` instead of `tablewrap`, causing `535 px` width at `320–390 px`. After fix, `scrollDeltaX = 0` at **`320, 375, 390, 720 (200% zoom equivalent), 768, 1024, 1366, 1440, 1920 px`** in both dark and light themes.
