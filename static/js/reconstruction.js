import { $, $$, clear, debounce, errorNotice, fmt, h, kpiStrip, kvList, toast } from "./app.js";
import { apiGet, apiPost, dataUriToBlob, saveBlob } from "./api.js";
import { lines } from "./charts.js";
import { buildComparisonPngDataUri, buildFilename, downloadClientZip, exportChartPngDataUri } from "./downloads.js";

const S = { overview: null, split: "heldout", cls: null, index: 0, k: 50, count: 0, last: null, gallery: null, seq: 0 };
const el = { k: $("#f-k"), kOut: $("#k-out"), cls: $("#f-class"), counter: $("#img-counter") };

function savePng(uri, name) { saveBlob(dataUriToBlob(uri), name); }

function setPressedK() {
  $$("#k-picks .kbtn").forEach((b) => b.setAttribute("aria-pressed", String(Number(b.dataset.k) === S.k)));
  $$("#gallery button").forEach((b) => (Number(b.dataset.k) === S.k ? b.setAttribute("aria-current", "true") : b.removeAttribute("aria-current")));
}

function drawCharts() {
  const o = S.overview; if (!o) return;
  const k = S.k;
  const mark = (t) => ({ shapes: [{ type: "line", yref: "paper", x0: k, x1: k, y0: 0, y1: 1, line: { color: t.accent, width: 1.5, dash: "dash" } }] });
  lines($("#chart-mse"), {
    series: [{ name: "In-sample (training images)", x: o.k, y: o.mse_fit }, { name: "Held-out (test images)", x: o.k, y: o.mse_heldout }],
    xTitle: "Components kept (k)", yTitle: "Dataset reconstruction MSE", logY: $("#mse-log").checked, extra: mark, filename: "dimenlab-reconstruction-mse",
  });
  const fitN = o.model.fit_samples, heldN = o.model.heldout_samples;
  $("#chart-mse-caption").textContent = `Averaged over ${fmt.int(fitN)} training and ${fmt.int(heldN)} test images (precomputed for every k). At k=${k}: in-sample ${fmt.mse(o.mse_fit[k - 1])}, held-out ${fmt.mse(o.mse_heldout[k - 1])}. The gap is the cost of generalising to unseen images.`;
  const cum = o.cumulative_explained_variance.map((v) => v * 100);
  lines($("#chart-var"), { series: [{ name: "Cumulative explained variance", x: o.k, y: cum }], xTitle: "Components kept (k)", yTitle: "Cumulative variance (%)", yRange: [0, 100.5], extra: mark, filename: "dimenlab-reconstruction-variance", legend: false });
  $("#chart-var-caption").textContent = `${cum[k - 1].toFixed(2)}% of the training images' variance is kept at k=${k}. Feature reduction does not mean the same thing: it only counts numbers stored.`;
}

function renderResult(d) {
  S.last = d;
  S.count = d.count;
  S.index = d.index;
  $("#img-original").src = d.images.original;
  $("#img-recon").src = d.images.reconstruction;
  $("#img-error").src = d.images.error;
  $("#img-original").alt = `Original ${d.label_name} image`;
  $("#img-recon").alt = `${d.label_name} reconstructed from ${d.n_components} components`;
  $("#recon-title").textContent = `${d.label_name}, ${d.split === "fit" ? "in-sample (training)" : "held-out (test)"} image`;
  $("#cap-original").textContent = d.row_id;
  $("#cap-recon-title").textContent = `Reconstruction (k=${d.n_components})`;
  $("#cap-recon").textContent = `MSE ${fmt.mse(d.metrics.image_mse)}`;
  $("#cap-error").textContent = `scaled to max ${d.metrics.error_display_max.toFixed(3)}`;
  el.counter.textContent = `${d.index + 1} of ${fmt.int(d.count)}${d.class_name ? ` (${d.class_name})` : ""}`;
  const m = d.metrics;
  kpiStrip($("#recon-kpis"), [
    { label: "Components kept", value: fmt.int(d.n_components), unit: "of 784", note: "output dimensionality of the PCA" },
    { label: "Explained variance", value: fmt.pct(m.explained_variance, 2), note: "cumulative, model fit data" },
    { label: "This image's MSE", value: fmt.mse(m.image_mse), note: "single image, unclipped", info: "Mean over the 784 pixels of (x - x_hat)^2 in normalised 0-1 pixel space." },
    { label: "Dataset MSE, in-sample", value: fmt.mse(m.dataset_mse_fit), note: `${fmt.int(d.model.fit_samples)} training images` },
    { label: "Dataset MSE, held-out", value: fmt.mse(m.dataset_mse_heldout), note: `${fmt.int(d.model.heldout_samples)} test images, not used to fit` },
    { label: "Feature reduction", value: fmt.pctValue(m.feature_reduction_pct), info: "(1 - k / 784) x 100. Counts features only; it is not a measure of retained information." },
  ]);
  $("#recon-formula").textContent = `Feature reduction = (1 - ${d.n_components} / 784) x 100 = ${fmt.pctValue(m.feature_reduction_pct)}   |   ${m.pixels_clipped_for_display} of 784 reconstructed pixels fell outside 0-1 and were clipped for display only`;
  $("#def-mse").textContent = d.metric_definition;
  $("#model-sub").textContent = `${d.model.max_components}-component model, ${d.model.source.split(":")[0].toLowerCase()}`;
  $("#split-hint").textContent = d.split_label;
  setPressedK();
  $("#dl-recon").onclick = () => { savePng(d.images.reconstruction, `dimenlab_reconstruction_${d.row_id}_k${d.n_components}.png`); toast("Reconstruction saved as PNG.", "success"); };
  $("#dl-orig").onclick = () => { savePng(d.images.original, `dimenlab_original_${d.row_id}.png`); toast("Original image saved as PNG.", "success"); };
  $("#dl-err").onclick = () => { savePng(d.images.error, `dimenlab_error_${d.row_id}_k${d.n_components}.png`); toast("Error heatmap saved as PNG.", "success"); };
  $("#dl-zip").onclick = async () => {
    const btn = $("#dl-zip");
    btn.disabled = true;
    try {
      const entries = [
        { filename: buildFilename("Recon", `${d.row_id}_k${d.n_components}`, "28x28", "png"), dataUri: d.images.reconstruction },
        { filename: buildFilename("Original", `${d.row_id}`, "28x28", "png"), dataUri: d.images.original },
        { filename: buildFilename("ErrorHeatmap", `${d.row_id}_k${d.n_components}`, "28x28", "png"), dataUri: d.images.error },
        { filename: buildFilename("Recon", `Metrics_k${d.n_components}`, "", "json"), text: JSON.stringify({ row_id: d.row_id, split: d.split, label_name: d.label_name, n_components: d.n_components, metrics: d.metrics, model: d.model }, null, 2) },
      ];
      try {
        entries.push({ filename: buildFilename("Recon", `Comparison_k${d.n_components}`, "", "png"), dataUri: await buildComparisonPngDataUri(d.images.original, d.images.reconstruction, "Original", `PCA k=${d.n_components}`) });
      } catch { /* optional */ }
      try {
        entries.push({ filename: "mse_vs_k_chart.png", dataUri: await exportChartPngDataUri($("#chart-mse"), 1200, 640) });
      } catch { /* optional */ }
      const saved = await downloadClientZip(entries, buildFilename("FashionMNIST_Recon", `k${d.n_components}`, "", "zip"));
      toast(`Saved ${saved} (${entries.length} files)`, "success");
    } catch (err) { toast(err?.message || "ZIP creation failed.", "error"); } finally { btn.disabled = false; }
  };
}

function renderGallery(d) {
  if (!d.gallery) return;
  S.gallery = d.gallery;
  const tiles = [{ k: 0, image: d.images.original, label: "Original", sub: "" }, ...d.gallery.map((g) => ({ k: g.k, image: g.image, label: `k = ${g.k}`, sub: `MSE ${g.image_mse.toFixed(4)}` }))];
  clear($("#gallery")).append(...tiles.map((t) => h("button", { type: "button", "data-k": t.k || null, "aria-label": t.k ? `Show reconstruction with ${t.k} components` : "Original image", disabled: t.k === 0 || null, onclick: () => t.k && setK(t.k) },
    h("img", { src: t.image, alt: "", width: 112, height: 112 }), h("div", { text: t.label }), h("div", { class: "faint", text: t.sub }))));
  setPressedK();
}

let inflight = 0;
async function load({ gallery = false } = {}) {
  const seq = ++S.seq, body = { split: S.split, index: S.index, n_components: S.k };
  if (S.cls !== null) body.class = S.cls;
  if (gallery || !S.gallery) body.gallery_ks = S.overview.quick_picks;
  inflight++;
  $("#recon-main").style.opacity = "0.85";
  try {
    const res = await apiPost("/api/reconstruct", body);
    if (seq !== S.seq) return;                       // a newer request superseded this one
    clear($("#recon-error"));
    renderResult(res.data);
    renderGallery(res.data);
    drawCharts();
  } catch (err) {
    if (seq !== S.seq) return;
    clear($("#recon-error")).append(errorNotice(err, { onRetry: () => load({ gallery: true }) }));
    toast(err.message, "error");
  } finally {
    inflight--;
    if (!inflight) $("#recon-main").style.opacity = "";
  }
}
const loadSoon = debounce(() => load(), 120);

function setK(k) {
  S.k = Math.min(Math.max(1, Math.round(k)), S.overview.max_components);
  el.k.value = String(S.k);
  el.kOut.textContent = String(S.k);
  setPressedK();
  loadSoon();
}

function changeImage(index, { fresh = true } = {}) {
  S.index = Math.max(0, index);
  load({ gallery: fresh });
}

function buildControls(o) {
  $("#recon-controls").addEventListener("submit", (e) => e.preventDefault());
  el.k.max = String(o.max_components);
  clear($("#k-picks")).append(...o.quick_picks.map((k) => h("button", { type: "button", class: "kbtn", "data-k": k, "aria-pressed": String(k === S.k), onclick: () => setK(k) }, String(k))));
  const fillClasses = () => {
    const counts = o.class_counts[S.split];
    clear(el.cls).append(h("option", { value: "", text: "All classes" }), ...o.class_names.map((n, i) => h("option", { value: String(i), text: `${i}: ${n} (${counts[i]})` })));
    el.cls.value = S.cls === null ? "" : String(S.cls);
  };
  fillClasses();
  $$('input[name="split"]').forEach((r) => r.addEventListener("change", () => { S.split = r.value; if (!r.checked) return; S.index = 0; fillClasses(); load({ gallery: true }); }));
  el.cls.addEventListener("change", () => { S.cls = el.cls.value === "" ? null : Number(el.cls.value); S.index = 0; load({ gallery: true }); });
  el.k.addEventListener("input", () => setK(Number(el.k.value)));
  $("#prev-btn").addEventListener("click", () => changeImage((S.index - 1 + Math.max(S.count, 1)) % Math.max(S.count, 1)));
  $("#next-btn").addEventListener("click", () => changeImage((S.index + 1) % Math.max(S.count, 1)));
  $("#random-btn").addEventListener("click", () => changeImage(Math.floor(Math.random() * Math.max(S.count, 1))));
  $("#mse-log").addEventListener("change", drawCharts);
  clear($("#model-info")).append(h("h3", { text: "Model and provenance", style: "margin-bottom:8px" }), kvList([
    ["Model", `PCA, ${o.model.max_components} components, ${o.model.solver} SVD`],
    ["Fitted on", `${fmt.int(o.model.fit_samples)} official training-set images`],
    ["Held-out set", `${fmt.int(o.model.heldout_samples)} official test-set images`],
    ["Computed", `offline on ${fmt.date(o.model.generated_utc)} (precomputed)`],
    ["Libraries", `scikit-learn ${o.model.libraries["scikit-learn"]}, NumPy ${o.model.libraries.numpy}`],
    ["Pixel space", o.model.pixel_space],
  ]));
}

(async () => {
  try {
    S.overview = (await apiGet("/api/demo/fashion_reconstruction")).data;
    buildControls(S.overview);
    await load({ gallery: true });
  } catch (err) {
    clear($("#recon-error")).append(errorNotice(err));
  }
})();
