import { $, config, fmt } from "./app.js";
import { initEmbeddingLab } from "./embedlab.js";
import { umapKpis } from "./results.js";

// Hide result panels until there is a result (there is no precomputed UMAP demo).
const hideResults = (hide) => { for (const el of ["#resultbar", "#kpis", "#scatter", "#exports"]) { const n = $(el); if (n) n.hidden = hide; } $("#notes").closest(".panel").hidden = hide; $("#prep").closest("section").hidden = hide; $("#umap-empty").hidden = !hide; };

const { lab } = initEmbeddingLab({
  endpoint: "/api/reduce/umap", demoId: null, label: "UMAP", kpis: umapKpis,
  defaults: { dataset: "fashion_mnist", sample_size: Math.min(500, config.max_umap_samples), n_neighbors: 15, min_dist: 0.1, metric: "euclidean", n_components: 2, seed: 42, scaling: "" },
  caption: (r) => `Computed live: ${fmt.int(r.metrics.samples_processed)} samples, n_neighbors ${r.params.n_neighbors}, min_dist ${r.params.min_dist}, ${r.params.metric} distance.`,
});

hideResults(true);
const originalRender = lab.render;
lab.render = (...args) => { hideResults(false); originalRender(...args); };

if (!config.umap_available) {
  for (const el of lab.form.querySelectorAll("input, select, button")) el.disabled = true;
  lab.form.setAttribute("aria-disabled", "true");
}
