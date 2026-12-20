import { $, $$, fmt } from "./app.js";
import { apiGet } from "./api.js";
import { scatter } from "./charts.js";

const demos = {};

function fill(key, text) { $$(`[data-fill="${key}"]`).forEach((n) => { n.textContent = text; }); }

function drawHero(which) {
  const r = demos[which];
  if (!r) return;
  const evr = r.variance?.explained_variance_ratio;
  const pca = which === "pca";
  scatter($("#hero-chart"), r.points, {
    labelNames: r.label_names, ordinal: false, dims: 2, clusterLabels: true,
    axisTitles: pca ? ["PC1", "PC2"] : ["t-SNE 1", "t-SNE 2"], hoverAxes: pca ? ["PC1", "PC2"] : ["t-SNE 1", "t-SNE 2"],
    filename: `dimenlab-hero-${which}`,
  });
  const n = fmt.int(r.metrics.samples_processed);
  $("#hero-caption").textContent = pca
    ? `${n} Fashion-MNIST images on their first two principal components, which together hold ${((evr[0] + evr[1]) * 100).toFixed(1)}% of the variance. The 120-component PCA keeps ${fmt.pct(r.metrics.total_explained_variance, 1)}. Classes overlap here because two components cannot hold much of 784 dimensions.`
    : `${n} images after PCA to ${r.dimensions.input_to_tsne} components, then t-SNE (perplexity ${r.params.perplexity}). Trustworthiness ${fmt.num(r.metrics.trustworthiness, 3)}, KL divergence ${fmt.num(r.metrics.kl_divergence, 3)}. Cluster sizes and gaps in this map are not measurements.`;
}

(async () => {
  try {
    const [list, pca, tsne] = await Promise.all([apiGet("/api/datasets"), apiGet("/api/demo/fashion_pca"), apiGet("/api/demo/fashion_tsne")]);
    demos.pca = pca.data;
    demos.tsne = tsne.data;

    const fashion = list.data.datasets.find((d) => d.id === "fashion_mnist");
    if (fashion?.sample) {
      fill("bundled-total", fmt.int(fashion.rows));
      fill("bundled-split", `${fmt.int(fashion.sample.fit_total)} / ${fmt.int(fashion.sample.heldout_total)}`);
    }
    const p = pca.data;
    fill("demo-n", fmt.int(p.metrics.samples_processed));
    fill("demo-seed", String(p.params.seed ?? 42));
    fill("f-orig", fmt.int(p.dimensions.original));
    fill("f-pca", fmt.int(p.dimensions.output));
    fill("f-pca-note", `PCA components keep ${fmt.pct(p.metrics.total_explained_variance, 1)} of the variance`);
    fill("f-map-note", "dimensions in a plot (PCA, t-SNE or UMAP)");
    $("#funnel-note").textContent = `PCA from ${fmt.int(p.dimensions.original)} to ${fmt.int(p.dimensions.output)} features removes ${fmt.pctValue(p.metrics.feature_reduction_pct, 2)} of the features and keeps ${fmt.pct(p.metrics.total_explained_variance, 2)} of the variance (measured on ${fmt.int(p.metrics.samples_processed)} images). Reconstruction MSE is ${fmt.mse(p.metrics.reconstruction_mse)} in-sample and ${fmt.mse(p.metrics.reconstruction_mse_heldout)} on held-out images. The 2D step is only for looking: it is a separate, much lossier reduction.`;

    drawHero("pca");
    $$('input[name="hero-algo"]').forEach((r) => r.addEventListener("change", () => r.checked && drawHero(r.value)));
  } catch (err) {
    $("#hero-caption").textContent = `The precomputed demo could not be loaded (${err.message}). The laboratories still work.`;
  }
})();
