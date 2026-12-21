import { $, $$, clear, config, exportBar, fmt, h, kpiStrip, resultBar, table } from "./app.js";
import { bar, classColor, classSymbol, resizeAll, scatter } from "./charts.js";
import { Inspector } from "./inspector.js";
import { Lab } from "./lab.js";
import { renderInterpretation } from "./history.js";

const NAMES = { pca: "PCA", tsne: "t-SNE", umap: "UMAP" };
const state = { result: null, hidden: new Set(), inspector: new Inspector($("#cmp-inspector")) };

function methodPts(r, m) {
  const c = r.methods[m].coords;
  return { ids: r.shared.ids, labels: r.shared.labels, x: c.x, y: c.y, z: c.z };
}

function filtered(pts, hidden) {
  if (!hidden.size || !pts.labels) return pts;
  const keep = pts.labels.map((l, i) => (hidden.has(l) ? -1 : i)).filter((i) => i >= 0);
  return { ids: keep.map((i) => pts.ids[i]), labels: keep.map((i) => pts.labels[i]), x: keep.map((i) => pts.x[i]), y: keep.map((i) => pts.y[i]), z: pts.z ? keep.map((i) => pts.z[i]) : null };
}

function drawPlots() {
  const r = state.result; if (!r) return;
  const dims = r.shared.output_dimensions;
  for (const m of r.method_order) {
    const pts = filtered(methodPts(r, m), state.hidden);
    scatter($(`#plot-${m}`), pts, {
      labelNames: r.label_names, ordinal: r.dataset.ordinal_labels, dims, legend: false, clusterLabels: dims === 2 && !!pts.labels,
      axisTitles: [1, 2, 3].map((i) => `${NAMES[m]} ${i}`), hoverAxes: [1, 2, 3].map((i) => `${NAMES[m]} ${i}`), filename: `dimenlab-compare-${m}-${r.dataset.id}`,
      onClick: (index) => { state.inspector.setContext({ pts, datasetId: r.dataset.id, labelNames: r.label_names, ordinal: r.dataset.ordinal_labels, custom: false }); state.inspector.show(index); },
    });
  }
}

function buildLegend(r) {
  const row = clear($("#class-legend"));
  if (!r.shared.labels) return;
  row.append(h("span", { class: "label", text: "Classes (click to show or hide in all plots)" }));
  const present = [...new Set(r.shared.labels)].sort((a, b) => a - b);
  for (const k of present) {
    const cb = h("input", { type: "checkbox", checked: true, "aria-label": `Show ${r.label_names?.[k] ?? k}` });
    cb.addEventListener("change", () => { if (cb.checked) state.hidden.delete(k); else state.hidden.add(k); drawPlots(); });
    const sw = h("span", { class: "swatch", style: `background:${classColor(k, r.dataset.ordinal_labels)};${classSymbol(k, r.dataset.ordinal_labels) === "diamond" ? "transform:rotate(45deg) scale(.85)" : "border-radius:50%"}` });
    row.append(h("label", { class: "chip" }, cb, sw, r.label_names?.[k] ?? String(k)));
  }
}

function metricsTable(r) {
  const order = r.method_order, M = (m) => r.methods[m];
  const cell = (v, f) => (v === null || v === undefined ? "N/A" : f(v));
  const rows = [
    ["Runtime (fit step)", ...order.map((m) => fmt.sec(M(m).runtime_seconds))],
    ["Input dimensions", ...order.map((m) => fmt.int(M(m).input_dim))],
    ["Output dimensions", ...order.map((m) => fmt.int(M(m).output_dim))],
    [`Trustworthiness (k=${M(order[0]).metrics.trustworthiness_k})`, ...order.map((m) => cell(M(m).metrics.trustworthiness, (v) => fmt.num(v, 4)))],
    ["Silhouette (known labels)", ...order.map((m) => cell(M(m).metrics.silhouette_labels, (v) => fmt.num(v, 3)))],
    ["Explained variance", ...order.map((m) => cell(M(m).metrics.explained_variance, (v) => fmt.pct(v, 2)))],
    ["Reconstruction MSE (in-sample)", ...order.map((m) => cell(M(m).metrics.reconstruction_mse, fmt.mse))],
    ["KL divergence (own objective)", ...order.map((m) => cell(M(m).metrics.kl_divergence, (v) => fmt.num(v, 3)))],
  ];
  clear($("#metrics-table")).append(table(["Metric", ...order.map((m) => NAMES[m])], rows, { rightFrom: 1 }));
  const d = r.metric_definitions;
  clear($("#metric-defs")).append(h("ul", { class: "list-tight small muted" },
    ["trustworthiness", "silhouette_labels", "explained_variance", "reconstruction_mse", "kl_divergence", "runtime_seconds"].filter((k) => d[k]).map((k) => h("li", {}, h("strong", { text: `${{ trustworthiness: "Trustworthiness", silhouette_labels: "Silhouette", explained_variance: "Explained variance", reconstruction_mse: "Reconstruction MSE", kl_divergence: "KL divergence", runtime_seconds: "Runtime" }[k]}: ` }), d[k]))));
}

function render(r, meta) {
  state.result = r;
  state.hidden = new Set();
  resultBar($("#resultbar"), r, meta);
  renderInterpretation($("#interpretation"), r.interpretation);
  const s = r.shared, order = r.method_order;
  kpiStrip($("#kpis"), [
    { label: "Samples (identical for every method)", value: fmt.int(s.samples), note: `of ${fmt.int(r.dataset.rows_available)} rows available` },
    { label: "Input features", value: fmt.int(s.input_features), note: `scaling: ${s.scaling}` },
    { label: "Output dimensions", value: fmt.int(s.output_dimensions), unit: "D (all methods)" },
    { label: "Methods compared", value: String(order.length), note: order.map((m) => NAMES[m]).join(", ") },
    { label: "Random seed", value: String(s.seed), note: "same seed everywhere" },
  ]);
  $("#cmp-sub").textContent = `${fmt.int(s.samples)} shared sample ids, ${r.mode === "precomputed" ? "precomputed" : "live"}`;
  buildLegend(r);

  const grid = clear($("#compare-grid"));
  grid.style.setProperty("--cols", String(order.length));
  for (const m of order) grid.append(h("div", {}, h("h3", { text: NAMES[m], style: "margin:0 0 6px" }), h("div", { class: "chart", id: `plot-${m}`, role: "img", "aria-label": `${NAMES[m]} embedding` })));
  state.inspector.setContext({ pts: methodPts(r, order[0]), datasetId: r.dataset.id, labelNames: r.label_names, ordinal: r.dataset.ordinal_labels, custom: false });
  $("#cmp-caption").textContent = `Each plot shows the same ${fmt.int(s.samples)} rows (same ids, same colours). Axes are not comparable between methods. Diamonds mark classes 9 and 10, which reuse a hue.`;
  drawPlots();
  metricsTable(r);

  bar($("#chart-runtime"), { x: order.map((m) => NAMES[m]), y: order.map((m) => r.methods[m].runtime_seconds), horizontal: true, xTitle: "", yTitle: "Seconds", hoverFmt: "%{x:.3f} s", filename: "dimenlab-runtime", text: order.map((m) => fmt.sec(r.methods[m].runtime_seconds)) });
  const rt = order.map((m) => [NAMES[m], r.methods[m].runtime_seconds]).sort((a, b) => a[1] - b[1]);
  $("#runtime-caption").textContent = `Wall-clock time of the fit step on ${r.mode === "precomputed" ? "the developer machine" : "this server"} for ${fmt.int(s.samples)} samples. ${rt.length > 1 ? `${rt[0][0]} took ${fmt.sec(rt[0][1])}; ${rt[rt.length - 1][0]} took ${fmt.sec(rt[rt.length - 1][1])}.` : ""} Speed alone says nothing about quality.`;

  clear($("#params-table")).append(table(["Method", "Parameters"], order.map((m) => [NAMES[m], Object.entries(r.methods[m].params).map(([k, v]) => `${k}=${v}`).join(", ")]), { rightFrom: 99, wrap: true }));

  const cols = clear($("#strengths"));
  cols.style.setProperty("--cols", String(order.length));
  for (const m of order) cols.append(h("div", {}, h("h3", { text: NAMES[m] }),
    h("h4", { text: "Strengths" }), h("ul", { class: "list-tight small muted" }, r.methods[m].strengths.map((t) => h("li", { text: t }))),
    h("h4", { text: "Limitations" }), h("ul", { class: "list-tight small muted" }, r.methods[m].limitations.map((t) => h("li", { text: t })))));

  clear($("#notes")).append(...(r.notes || []).map((n) => h("li", { text: n })));
  exportBar($("#exports"), () => state.result, ["embedding_csv", "config_json", "metrics_json", "metrics_csv", "report"]);
  resizeAll();
}

const lab = new Lab({
  form: $("#lab-form"), results: $("#results"), errorSlot: $("#error-slot"), endpoint: "/api/compare", demoId: "fashion_compare", label: "Comparison", render,
  defaults: { dataset: "fashion_mnist", sample_size: Math.min(300, config.max_compare_samples), method_pca: true, method_tsne: true, method_umap: false, n_components: 2, seed: 42, scaling: "", perplexity: 30, tsne_iter: Math.min(500, config.max_tsne_iter), n_neighbors: 15, min_dist: 0.1 },
});
lab.transformParams = (p) => {
  const methods = $$("[data-method]", lab.form).filter((el) => el.checked && !el.disabled).map((el) => el.dataset.method);
  for (const k of ["method_pca", "method_tsne", "method_umap"]) delete p[k];
  return { ...p, methods };
};
lab.checkParams = (p) => (p.methods.length ? null : "Select at least one method to compare.");
lab.showDemo();
