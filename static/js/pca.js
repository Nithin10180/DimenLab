import { $, h, clear, config, exportBar, fmt, kpiStrip, kvList, resultBar, table, toast } from "./app.js";
import { downloadFullPcaCsv } from "./api.js";
import { bar, heat, lines, seriesColor } from "./charts.js";
import { Lab, datasetInfo } from "./lab.js";
import { ScatterPanel } from "./scatterpanel.js";
import { pcaKpis } from "./results.js";
import { addHistory, renderInterpretation } from "./history.js";

const DEFAULTS = { dataset: "fashion_mnist", n_components: 120, sample_size: 2000, scaling: "", seed: 42, svd_solver: "auto", viz_dims: 3, variance_targets: true, drop_duplicates: false };
const state = { result: null };
const panel = new ScatterPanel($("#scatter"));

function render(r, meta) {
  state.result = r;
  const { metrics: m, dimensions: d, variance: v, timing } = r;
  resultBar($("#resultbar"), r, meta);
  renderInterpretation($("#interpretation"), r.interpretation);
  if (r.mode !== "precomputed") {
    addHistory({
      algorithm: "pca",
      label: `PCA ${r.dataset.id} k=${d.output}`,
      input_dims: `${r.dataset.rows_used}×${d.input_to_pca}`,
      output_dims: `${r.dataset.rows_used}×${d.output}`,
      params: { n_components: d.output, scaling: r.params?.scaling, solver: r.params?.svd_solver_used },
      metrics: { explained_var: Number(m.total_explained_variance.toFixed(4)), mse: m.reconstruction_mse },
      duration_s: r.timing?.total_seconds,
    });
  }

  kpiStrip($("#kpis"), pcaKpis(r));
  $("#formula").textContent = `Feature reduction = (1 - ${fmt.int(d.output)} / ${fmt.int(d.input_to_pca)}) x 100 = ${fmt.pctValue(m.feature_reduction_pct)}   |   output dimensionality ${fmt.int(d.output)}, visualisation dimensionality ${d.visualization}`;

  // Projection
  const evr = v.explained_variance_ratio;
  const ax = [0, 1, 2].map((i) => (evr[i] !== undefined ? `PC${i + 1} (${(evr[i] * 100).toFixed(1)}% of variance)` : `PC${i + 1}`));
  panel.set({
    pts: r.points, labelNames: r.label_names, ordinal: r.dataset.ordinal_labels, datasetId: r.dataset.id, custom: false,
    axisTitles: ax, hoverAxes: ["PC1", "PC2", "PC3"], filename: `dimenlab-pca-${r.dataset.id}`,
    subtitle: `${fmt.int(m.samples_processed)} samples, ${r.mode === "precomputed" ? "precomputed" : "live"}`,
    caption: `Showing the first ${d.visualization} of ${fmt.int(d.output)} computed components. PC1 and PC2 together explain ${evr[1] !== undefined ? ((evr[0] + evr[1]) * 100).toFixed(1) : (evr[0] * 100).toFixed(1)}% of the variance, so a 2D plot of this data is a heavily compressed view.`,
  });

  // Variance charts. Bars and scree show the first K (output) components; the cumulative curve shows every fitted
  // component because that is where the 90/95/99% targets are found.
  const shown = Math.min(evr.length, d.output);
  const comps = evr.map((_, i) => i + 1);
  const fittedNote = evr.length > shown ? ` Showing the first ${fmt.int(shown)} of ${fmt.int(evr.length)} fitted components; the rest were fitted to find the variance targets.` : "";
  bar($("#chart-var-bar"), { x: comps.slice(0, shown), y: evr.slice(0, shown).map((x) => x * 100), xTitle: "Principal component", yTitle: "Explained variance (%)", hoverFmt: "%{y:.3f}%", filename: "dimenlab-pca-variance" });
  $("#chart-var-bar-caption").textContent = `PC1 alone explains ${(evr[0] * 100).toFixed(1)}%; component ${shown} explains ${(evr[shown - 1] * 100).toFixed(3)}%.${fittedNote}`;

  const cum = v.cumulative.map((x) => x * 100);
  const targets = v.components_for_variance;
  lines($("#chart-var-cum"), {
    series: [{ name: "Cumulative explained variance", x: comps, y: cum },
      ...(targets ? [{ name: "Components for 90/95/99%", mode: "markers", color: seriesColor(1),
        x: Object.values(targets).filter((o) => o.components).map((o) => o.components), y: Object.values(targets).filter((o) => o.components).map((o) => o.variance_at_k * 100) }] : [])],
    xTitle: "Number of components", yTitle: "Cumulative variance (%)", yRange: [Math.min(...cum) > 50 ? 50 : 0, 100.5], filename: "dimenlab-pca-cumulative",
    extra: (t) => ({ shapes: [90, 95, 99].map((y) => ({ type: "line", xref: "paper", x0: 0, x1: 1, y0: y, y1: y, line: { color: t.text3, width: 1, dash: "dot" } })) }),
  });
  $("#chart-var-cum-caption").textContent = `${fmt.pct(v.cumulative[v.cumulative.length - 1], 2)} of the variance is kept at ${fmt.int(comps.length)} components. Dotted lines mark 90, 95 and 99%.`;

  drawScree();
  drawRecon();

  // Targets
  const tp = $("#targets-panel");
  tp.hidden = !targets;
  if (targets) {
    clear($("#targets")).append(
      table(["Variance target", "Components needed", "Variance at that count", "Feature reduction at that count"],
        Object.entries(targets).map(([pct, o]) => [`${pct}%`, o.components ? fmt.int(o.components) : "not reached", o.components ? fmt.pct(o.variance_at_k, 2) : "N/A",
          o.components ? fmt.pctValue((1 - o.components / d.input_to_pca) * 100) : "N/A"]), { rightFrom: 1 }),
      h("p", { class: "small faint", style: "margin-top:8px", text: `${v.target_note} Computed from all ${fmt.int(v.components_fitted)} components of this ${fmt.int(m.samples_processed)}-row sample; a different sample gives slightly different counts.` }));
  }

  drawLoadings(r);

  // Prep + notes
  const pp = r.preprocessing, p = r.params;
  clear($("#prep")).append(kvList([
    ["Dataset", `${r.dataset.name} (${fmt.int(r.dataset.rows_used)} of ${fmt.int(r.dataset.rows_available)} rows)`],
    ["Scaling", pp.scaling], ["Missing values", `${fmt.int(pp.imputation.missing_values)} (median imputation)`],
    ["Removed features", pp.removed_features_total ? `${pp.removed_features_total}: ${pp.removed_features.slice(0, 4).map((f) => `${f.feature} (${f.reason})`).join(", ")}${pp.removed_features_total > 4 ? ", ..." : ""}` : "none"],
    ["Duplicates removed", fmt.int(pp.duplicates_removed)], ["Shape before / after", `${pp.shape_before.join(" x ")} / ${pp.shape_after.join(" x ")}`],
    ["Data type", pp.dtype], ["SVD solver", p.svd_solver_used === p.svd_solver_requested ? p.svd_solver_used : `${p.svd_solver_used} (requested ${p.svd_solver_requested})`],
    ["Random seed", String(p.seed)],
  ]));
  clear($("#notes")).append(...[...r.notes, ...(pp.notes || [])].map((n) => h("li", { text: n })));
  exportBar(
    $("#exports"),
    () => state.result,
    ["pca_full_csv", "embedding_csv", "variance_csv", "config_json", "metrics_json", "metrics_csv", "report"],
    {
      pca_full_csv: {
        label: `Full reduced dataset (${fmt.int(d.output)} PCs, CSV)`,
        run: (res) => {
          const p = res.params || {};
          return downloadFullPcaCsv({
            dataset: res.dataset.id,
            n_components: p.n_components ?? d.output,
            sample_size: p.sample_size ?? m.samples_processed,
            scaling: p.scaling || null,
            seed: p.seed ?? 42,
            svd_solver: p.svd_solver_requested || p.svd_solver || "auto",
            viz_dims: p.viz_dims ?? d.visualization,
            classes: p.classes ?? null,
            variance_targets: Boolean(p.variance_targets),
            drop_duplicates: Boolean(p.drop_duplicates),
          });
        },
      },
    }
  );
}

function drawScree() {
  const r = state.result; if (!r) return;
  const shown = Math.min(r.variance.eigenvalues.length, r.dimensions.output);
  const eig = r.variance.eigenvalues.slice(0, shown), x = eig.map((_, i) => i + 1);
  lines($("#chart-scree"), { series: [{ name: "Eigenvalue", x, y: eig, mode: eig.length <= 40 ? "lines+markers" : "lines" }], xTitle: "Principal component", yTitle: "Eigenvalue", logY: $("#scree-log").checked, filename: "dimenlab-pca-scree" });
  $("#chart-scree-caption").textContent = `Eigenvalue = variance along each component, first ${fmt.int(shown)} shown. Look for the elbow where the curve flattens; tick Log scale to see the tail.`;
}

function drawRecon() {
  const r = state.result; if (!r) return;
  const c = r.reconstruction_curve, k = r.dimensions.output;
  lines($("#chart-recon"), {
    series: [{ name: "Reconstruction MSE", x: c.k, y: c.mse, mode: "lines+markers" }], xTitle: "Number of components k", yTitle: "Reconstruction MSE", logY: $("#recon-log").checked, filename: "dimenlab-pca-reconstruction-error",
    extra: (t) => ({ shapes: [{ type: "line", yref: "paper", x0: k, x1: k, y0: 0, y1: 1, line: { color: t.accent, width: 1.5, dash: "dash" } }] }),
  });
  $("#chart-recon-caption").textContent = `MSE falls from ${fmt.mse(c.mse[0])} at k=${c.k[0]} to ${fmt.mse(c.mse[c.mse.length - 1])} at k=${c.k[c.k.length - 1]}. Dashed line: your selected ${fmt.int(k)} components. Scope: ${c.scope}.`;
}

function drawLoadings(r) {
  const box = clear($("#loadings"));
  const L = r.loadings;
  if (!L) { box.append(h("p", { class: "muted", text: "Loadings are shown for image datasets (as eigen-images) and for datasets with up to 60 features. This dataset has more, so they are omitted to keep the response small." })); return; }
  if (L.type === "images") {
    $("#loadings-title").textContent = "Principal components as images (eigen-images)";
    box.append(h("div", { class: "imggrid big" }, L.images.map((src, i) => h("figure", {}, h("img", { src, alt: `Eigen-image of principal component ${i + 1}`, width: 112, height: 112 }), h("figcaption", { text: `PC${i + 1} (${(r.variance.explained_variance_ratio[i] * 100).toFixed(1)}%)` })))),
      h("p", { class: "small faint", style: "margin-top:10px", text: L.note }));
  } else {
    $("#loadings-title").textContent = "Principal component loadings (heatmap)";
    const holder = h("div", { class: "chart short", id: "chart-loadings", role: "img", "aria-label": "Heatmap of component loadings" });
    box.append(holder, h("p", { class: "small faint", text: "Each cell is the weight of a feature in a component (blue negative, red positive). Rows are components." }));
    heat(holder, { z: L.values, x: L.features, y: L.components, xTitle: "Feature", yTitle: "Component", colorbarTitle: "loading", hoverLabel: "loading", filename: "dimenlab-pca-loadings" });
  }
}

const lab = new Lab({ form: $("#lab-form"), results: $("#results"), errorSlot: $("#error-slot"), endpoint: "/api/reduce/pca", demoId: "fashion_pca", defaults: DEFAULTS, label: "PCA", render });

// Keep n_components valid for the chosen dataset and sample size.
async function syncComponents(announce = false) {
  const form = lab.form, input = form.elements.n_components, hint = $("#hint-n_components");
  try {
    const info = (await datasetInfo()).find((d) => d.id === form.elements.dataset.value);
    if (!info) return;
    const rows = info.id === "fashion_mnist" ? Math.min(info.sample?.fit_total ?? 5000, Number(form.elements.sample_size.value)) : Math.min(info.rows, Number(form.elements.sample_size.value));
    const max = Math.max(2, Math.min(config.max_pca_components, info.features, rows));
    input.max = String(max);
    hint.textContent = `${fmt.int(info.features)} features and about ${fmt.int(rows)} rows, so at most ${fmt.int(max)} components (min of rows, features and the ${fmt.int(config.max_pca_components)} server cap).`;
    if (Number(input.value) > max) { input.value = String(max); if (announce) toast(`Components lowered to ${max}, the maximum for this dataset and sample size.`, "info"); }
  } catch { /* hints are optional */ }
}
lab.form.elements.dataset.addEventListener("change", () => syncComponents(true));
lab.form.elements.sample_size.addEventListener("change", () => syncComponents(true));
$("#scree-log").addEventListener("change", drawScree);
$("#recon-log").addEventListener("change", drawRecon);
syncComponents();
lab.showDemo();
