/* Turns API result objects into KPI items and scatter-panel arguments. One definition per algorithm,
   shared by the PCA, t-SNE, UMAP and custom-upload pages. */

import { fmt } from "./app.js";

export function pcaKpis(r) {
  const { metrics: m, dimensions: d, timing } = r;
  const held = m.reconstruction_mse_heldout;
  return [
    { label: "Original dimensionality", value: fmt.int(d.original), unit: "features", note: d.input_to_pca !== d.original ? `${fmt.int(d.input_to_pca)} after removing constant features` : null },
    { label: "Reduced dimensionality", value: fmt.int(d.output), unit: "components", note: `plot shows the first ${d.visualization}`,
      info: "Output dimensionality is how many components PCA computed. Visualisation dimensionality is how many of the first components are drawn." },
    { label: "Feature reduction", value: fmt.pctValue(m.feature_reduction_pct), info: "(1 - reduced features / original features) x 100. It counts features only; it does not say how much information is kept." },
    { label: "Total explained variance", value: fmt.pct(m.total_explained_variance, 2), note: `cumulative at ${fmt.int(d.output)} components`, info: "Share of the sample's total variance captured by the kept components." },
    { label: "Reconstruction MSE", value: fmt.mse(m.reconstruction_mse), note: `in-sample${held !== null && held !== undefined ? `; held-out ${fmt.mse(held)}` : ""}`,
      info: "Mean of (x - x_hat)^2 over samples and features, in unscaled feature space, with x_hat unclipped. In-sample: PCA was fitted on these same rows." },
    { label: "Execution time", value: fmt.sec(timing.fit_transform_seconds), note: "PCA fit and transform only" },
    { label: "Samples processed", value: fmt.int(m.samples_processed), note: `of ${fmt.int(r.dataset.rows_available)} rows available` },
  ];
}

export function tsneKpis(r) {
  const { metrics: m, dimensions: d, timing, pca_preprocessing: pp } = r;
  return [
    { label: "Samples processed", value: fmt.int(m.samples_processed), note: `of ${fmt.int(r.dataset.rows_available)} rows available` },
    { label: "Input dimensions", value: fmt.int(d.original), unit: "features", note: pp ? `PCA to ${fmt.int(pp.components_used)} first (${fmt.pct(pp.variance_retained, 1)} variance kept), then t-SNE` : "no PCA pre-reduction" },
    { label: "Output dimensions", value: fmt.int(d.output), unit: "D embedding" },
    { label: "KL divergence", value: fmt.num(m.kl_divergence, 3), note: "t-SNE's own objective", info: r.metric_notes.kl_divergence },
    { label: "Trustworthiness", value: fmt.num(m.trustworthiness, 4), note: `neighbours k = ${m.trustworthiness_k}`, info: r.metric_notes.trustworthiness },
    { label: "Iterations run", value: fmt.int(m.iterations_run), note: `limit ${fmt.int(r.params.max_iter)}` },
    { label: "Execution time", value: fmt.sec(timing.fit_transform_seconds), note: pp ? `t-SNE only; PCA step ${fmt.sec(pp.seconds)}` : "t-SNE fit only" },
  ];
}

export function umapKpis(r) {
  const { metrics: m, dimensions: d, timing } = r;
  return [
    { label: "Samples processed", value: fmt.int(m.samples_processed), note: `of ${fmt.int(r.dataset.rows_available)} rows available` },
    { label: "Input dimensions", value: fmt.int(d.input_to_umap), unit: "features" },
    { label: "Output dimensions", value: fmt.int(d.output), unit: "D embedding" },
    { label: "Trustworthiness", value: fmt.num(m.trustworthiness, 4), note: `neighbours k = ${m.trustworthiness_k}`, info: r.metric_notes.trustworthiness },
    { label: "Execution time", value: fmt.sec(timing.fit_transform_seconds), note: "UMAP fit only" },
  ];
}

const NA_LABELS = { explained_variance: "Explained variance", reconstruction_mse: "Reconstruction MSE", classification_accuracy: "Classification accuracy" };

/** Metrics that do not exist for this method, shown explicitly as N/A with the reason (never a made-up number). */
export function naKpis(r) {
  if (!r.not_applicable) return null;
  return Object.entries(r.not_applicable).map(([k, reason]) => ({ label: NA_LABELS[k] || k, value: "N/A", na: true, note: reason }));
}

const PREFIX = { pca: "PC", tsne: "t-SNE ", umap: "UMAP " };

export function scatterArgs(r, extra = {}) {
  const name = PREFIX[r.algorithm] || "Dim ";
  const n = r.metrics.samples_processed;
  return {
    pts: r.points, labelNames: r.label_names, ordinal: r.dataset.ordinal_labels, datasetId: r.dataset.id, custom: false,
    axisTitles: [1, 2, 3].map((i) => `${name}${i}`), hoverAxes: [1, 2, 3].map((i) => `${name}${i}`),
    filename: `dimenlab-${r.algorithm}-${r.dataset.id}`,
    subtitle: `${fmt.int(n)} samples, ${r.mode === "precomputed" ? "precomputed" : "live"}`,
    caption: "", ...extra,
  };
}

export function paramRows(r) {
  const p = r.params, pp = r.preprocessing;
  const rows = [["Dataset", `${r.dataset.name} (${fmt.int(r.dataset.rows_used)} of ${fmt.int(r.dataset.rows_available)} rows)`]];
  for (const [k, v] of Object.entries(p)) {
    if (["classes", "sample_size"].includes(k) || v === null || v === undefined) continue;
    rows.push([k.replace(/_/g, " "), Array.isArray(v) ? v.join(", ") : String(v)]);
  }
  rows.push(["missing values", `${fmt.int(pp.imputation.missing_values)} (median imputation)`],
    ["removed features", pp.removed_features_total ? `${pp.removed_features_total}: ${pp.removed_features.slice(0, 4).map((f) => `${f.feature} (${f.reason})`).join(", ")}` : "none"],
    ["shape before / after", `${pp.shape_before.join(" x ")} / ${pp.shape_after.join(" x ")}`]);
  return rows;
}
