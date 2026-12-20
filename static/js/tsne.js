import { config, fmt } from "./app.js";
import { initEmbeddingLab } from "./embedlab.js";
import { tsneKpis } from "./results.js";

initEmbeddingLab({
  endpoint: "/api/reduce/tsne", demoId: "fashion_tsne", label: "t-SNE", kpis: tsneKpis,
  defaults: { dataset: "fashion_mnist", sample_size: Math.min(500, config.max_tsne_samples), perplexity: 30, learning_rate: "auto", max_iter: config.default_tsne_iter, seed: 42, init: "pca", pca_preprocess: true, pca_components: 50, n_components: 2, scaling: "" },
  caption: (r) => `${r.mode === "precomputed" ? "Precomputed on the developer machine" : "Computed live"}: ${fmt.int(r.metrics.samples_processed)} samples, perplexity ${r.params.perplexity}, ${fmt.int(r.params.max_iter)} max iterations. Distances between clusters and cluster sizes are not meaningful; click a point to see the original item.`,
  extraCheck: (p) => (typeof p.learning_rate === "number" && (p.learning_rate < 10 || p.learning_rate > 1000) ? "Learning rate must be 'auto' or a number from 10 to 1000." : (Number.isNaN(p.learning_rate) ? "Learning rate must be 'auto' or a number from 10 to 1000." : null)),
});
