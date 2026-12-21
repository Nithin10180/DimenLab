/* Controller for the t-SNE and UMAP laboratories (same layout, different parameters and metrics). */

import { $, h, clear, config, exportBar, fmt, kpiStrip, kvList, resultBar, toast } from "./app.js";
import { Lab, datasetInfo } from "./lab.js";
import { ScatterPanel } from "./scatterpanel.js";
import { naKpis, paramRows, scatterArgs } from "./results.js";
import { addHistory, renderInterpretation } from "./history.js";

export function initEmbeddingLab({ endpoint, demoId, defaults, label, kpis, caption, extraCheck, onFormReady }) {
  const panel = new ScatterPanel($("#scatter"));
  const state = { result: null };

  function render(r, meta) {
    state.result = r;
    resultBar($("#resultbar"), r, meta);
    renderInterpretation($("#interpretation"), r.interpretation);
    if (r.mode !== "precomputed") {
      addHistory({
        algorithm: r.algorithm,
        label: `${label} ${r.dataset.id} (${r.dimensions.output}D)`,
        input_dims: `${r.metrics.samples_processed}×${r.dimensions.original}`,
        output_dims: `${r.metrics.samples_processed}×${r.dimensions.output}`,
        params: { seed: r.params?.seed, perplexity: r.params?.perplexity, n_neighbors: r.params?.n_neighbors, min_dist: r.params?.min_dist },
        metrics: { trustworthiness: r.metrics?.trustworthiness, kl: r.metrics?.kl_divergence ?? null },
        duration_s: r.timing?.total_seconds,
      });
    }
    kpiStrip($("#kpis"), kpis(r));
    const na = naKpis(r);
    $("#na-panel").hidden = !na;
    if (na) kpiStrip($("#na"), na);
    panel.set(scatterArgs(r, { caption: caption(r) }));
    clear($("#prep")).append(kvList(paramRows(r)));
    clear($("#notes")).append(...(r.notes || []).map((n) => h("li", { text: n })));
    exportBar($("#exports"), () => state.result, ["embedding_csv", "config_json", "metrics_json", "metrics_csv", "report"]);
  }

  const lab = new Lab({
    form: $("#lab-form"), results: $("#results"), errorSlot: $("#error-slot"), endpoint, demoId, defaults, label, render,
    checkParams: (p) => {
      if (p.perplexity !== undefined && p.sample_size !== undefined && p.perplexity >= Math.min(p.sample_size, 100000) && p.dataset === "fashion_mnist")
        return `Perplexity (${p.perplexity}) must be smaller than the sample size (${p.sample_size}).`;
      return extraCheck ? extraCheck(p) : null;
    },
  });

  // Keep sample-size limits and the PCA pre-reduction hint honest for the selected dataset.
  const form = lab.form;
  async function syncDataset(announce = false) {
    try {
      const info = (await datasetInfo()).find((d) => d.id === form.elements.dataset.value);
      if (!info) return;
      const rows = info.id === "fashion_mnist" ? (info.sample?.fit_total ?? 5000) : info.rows;
      const hint = $("#hint-sample_size");
      if (hint) hint.textContent = `${info.name}: ${fmt.int(rows)} rows available, ${fmt.int(info.features)} features. Smaller datasets use all their rows.`;
      const pc = form.elements.pca_components;
      if (pc) {
        const maxPc = Math.max(2, Math.min(200, info.features - 1));
        pc.max = String(maxPc);
        const ph = $("#hint-pca_components");
        if (ph) ph.textContent = info.features <= 50
          ? `This dataset has only ${info.features} features, so PCA pre-reduction is skipped automatically.`
          : `Reduces ${fmt.int(info.features)} features to this many before t-SNE (never more than rows - 1 or features).`;
        if (Number(pc.value) > maxPc) { pc.value = String(maxPc); if (announce) toast(`PCA components lowered to ${maxPc} for this dataset.`, "info"); }
      }
    } catch { /* hints are optional */ }
  }
  form.elements.dataset.addEventListener("change", () => syncDataset(true));
  const pcaToggle = form.elements.pca_preprocess;
  const syncPcaField = () => { if (form.elements.pca_components) form.elements.pca_components.disabled = !pcaToggle.checked; };
  pcaToggle?.addEventListener("change", syncPcaField);
  form.addEventListener("change", syncPcaField);
  syncDataset();
  syncPcaField();
  onFormReady?.(lab);
  lab.showDemo();   // no-op when the page has no precomputed demo (UMAP)
  return { lab, panel, state };
}
