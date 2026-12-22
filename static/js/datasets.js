import { $, $$, clear, debounce, emptyState, errorNotice, fmt, h, initTabs, kpiStrip, kvList, table, toast } from "./app.js";
import { apiGet } from "./api.js";
import { bar, classColor, heat, hist, resizeAll } from "./charts.js";
import { buildFilename, downloadCsv, downloadJson } from "./downloads.js";
import { datasetInfo } from "./lab.js";

const form = $("#ds-controls");
const S = { info: [], dataset: "fashion_mnist", classes: null, summary: null, seq: 0, drawn: new Set(), previewFor: null };

const sampleEl = $("#f-sample");
const MAX_SAMPLE = 2000;

function currentArgs() {
  const q = new URLSearchParams({ sample: sampleEl.value, seed: $("#f-seed").value || "42" });
  if (S.classes && S.classes.length) q.set("classes", S.classes.join(","));
  return q;
}

// ----------------------------------------------------------------------- tabs
initTabs($("#ds-tabs"), (paneId) => {
  if (!S.summary) return;
  renderPane(paneId);
  resizeAll($(`#${paneId}`));
});

// --------------------------------------------------------------------- renders
function renderOverview(s) {
  const m = s.missing, ps = s.pixel_summary;
  kpiStrip($("#ds-kpis"), [
    { label: "Rows in this view", value: fmt.int(s.rows_in_view), note: `of ${fmt.int(s.rows_available)} available` },
    { label: "Features", value: fmt.int(s.features), note: s.is_image ? `${s.image_shape.join(" x ")} pixels` : "numeric columns" },
    { label: "Classes", value: s.classes === null || s.classes === undefined ? "none" : fmt.int(s.classes), note: s.ordinal_labels ? "ordinal bins of a hidden coordinate" : "known labels" },
    { label: "Missing values", value: fmt.int(m.total_missing), note: m.total_missing ? `${m.features_with_missing} features, ${m.percent_missing}%` : "none" },
    ps ? { label: "Mean pixel value", value: ps.mean.toFixed(3), note: `${ps.percent_zero.toFixed(1)}% of pixels are exactly 0 (background)` }
       : { label: "Samples per class", value: s.class_distribution ? fmt.int(Math.round(s.rows_in_view / s.class_distribution.length)) : "N/A", note: "average, in this view" },
  ]);

  const cd = s.class_distribution;
  const box = $("#chart-classes");
  if (cd && cd.length) {
    bar(box, { x: cd.map((c) => c.name), y: cd.map((c) => c.count), colors: cd.map((c) => classColor(c.label, s.ordinal_labels)), yTitle: "Rows", xTitle: "", hoverFmt: "%{y} rows", filename: `dimenlab-${s.id}-classes` });
    const counts = cd.map((c) => c.count);
    $("#chart-classes-caption").textContent = Math.max(...counts) === Math.min(...counts)
      ? `Perfectly balanced in this view: ${counts[0]} rows per class (the sample is stratified).`
      : `Largest class ${Math.max(...counts)} rows, smallest ${Math.min(...counts)}. Imbalance affects accuracy-style metrics; it does not change PCA or t-SNE directly.`;
  } else {
    clear(box).append(emptyState("info", "No labels", "This dataset has no class labels, so there is no class balance to show."));
    $("#chart-classes-caption").textContent = "";
  }

  $("#ds-desc").textContent = s.description;
  const src = s.source || {};
  clear($("#ds-source")).append(kvList([
    ["Provider", src.provider || "N/A"],
    ["Licence", src.license || "see DATASET_CREDITS.md"],
    ["Link", src.url ? h("a", { href: src.url, target: "_blank", rel: "noopener noreferrer", text: src.url.replace(/^https?:\/\//, "") }) : "N/A"],
    ["Note", src.note || ""],
  ].filter(([, v]) => v !== "")));
  clear($("#ds-note"));
  if (s.full_source) {
    const f = s.full_source;
    $("#ds-note").append(h("div", { class: "notice info", style: "margin-top:12px" }, h("div", {},
      h("p", {}, h("strong", { text: "Full source vs this app's sample. " }),
        `The official dataset has ${fmt.int(f.total)} images (${fmt.int(f.train)} train, ${fmt.int(f.test)} test). `, s.sample_note))));
  }
}

async function renderPreview() {
  const key = `${S.dataset}|${currentArgs()}`;
  if (S.previewFor === key) return;
  S.previewFor = key;
  clear($("#preview-table")).append(h("p", { class: "muted", text: "Loading rows..." }));
  try {
    const q = currentArgs(); q.set("sample", String(Math.min(Number(sampleEl.value), 50)));
    const d = (await apiGet(`/api/datasets/${encodeURIComponent(S.dataset)}/preview?${q}`)).data;
    $("#preview-note").textContent = `First ${d.rows.length} rows of the view${d.note ? `. ${d.note}` : ""}`;
    clear($("#preview-table")).append(table(d.columns, d.rows.map((r) => r.map((v) => String(v))), { rightFrom: Math.min(d.columns.length, d.columns.includes("label_name") ? 3 : 1) }));
  } catch (err) {
    S.previewFor = null;
    clear($("#preview-table")).append(errorNotice(err));
  }
}

function renderImages(s) {
  const mk = (img, cap) => h("figure", {}, h("img", { src: img.image, alt: cap, width: 112, height: 112, loading: "lazy" }), h("figcaption", { text: cap }));
  clear($("#sample-images")).append(...(s.sample_images || []).map((i) => mk(i, `${i.label_name ?? "unlabelled"} (${i.id})`)));
  clear($("#mean-images")).append(...(s.class_mean_images || []).map((i) => mk(i, i.label_name)));
}

function renderStats(s) {
  const box = clear($("#stats-body"));
  if (s.pixel_summary) {
    const p = s.pixel_summary;
    box.append(h("p", { class: "muted", text: `Image datasets have ${fmt.int(s.features)} columns that all mean the same thing (a pixel brightness), so one summary over all pixels is more useful than ${fmt.int(s.features)} rows.` }),
      table(["Statistic", "Value (normalised 0-1)"], [["Mean", p.mean], ["Standard deviation", p.std], ["Minimum", p.min], ["Maximum", p.max], ["Pixels exactly 0", `${p.percent_zero}%`]].map((r) => r.map(String))));
    return;
  }
  const rows = s.numeric_summary || [];
  if (!rows.length) { box.append(emptyState("info", "No statistics", "There are no numeric features to summarise.")); return; }
  const cols = ["feature", "count", "mean", "std", "min", "25%", "50%", "75%", "max"];
  box.append(table(["Feature", "Count", "Mean", "Std", "Min", "25%", "Median", "75%", "Max"], rows.map((r) => cols.map((c) => (r[c] === null || r[c] === undefined ? "N/A" : String(r[c])))), { rightFrom: 1 }));
}

function renderDist(s) {
  const grid = clear($("#dist-grid"));
  $("#dist-note").textContent = s.is_image ? "Histogram of every pixel value in the view (most pixels are background, so the first bar is tall)." : `Histograms of ${s.feature_distributions.length} feature${s.feature_distributions.length === 1 ? "" : "s"}${s.features > s.feature_distributions.length ? ` (the first ${s.feature_distributions.length} of ${s.features})` : ""}.`;
  s.feature_distributions.forEach((d, i) => {
    const id = `dist-${i}`;
    grid.append(h("div", {}, h("h3", { text: d.name, class: "small", style: "margin-bottom:4px" }), h("div", { class: "chart short", id, role: "img", "aria-label": `Histogram of ${d.name}` })));
    hist($(`#${id}`), { counts: d.counts, edges: d.edges, xTitle: d.name.length > 40 ? "value" : d.name, filename: `dimenlab-${s.id}-hist-${i}` });
  });
}

function renderCorr(s) {
  const box = clear($("#corr-body"));
  if (!s.correlation) { box.append(emptyState("info", "No correlation matrix", s.correlation_note || "Not available for this dataset.")); return; }
  box.append(h("p", { class: "small muted", text: "Pearson correlation between features. Red and blue are opposite signs; grey is no linear relationship." }),
    h("div", { class: "chart tall", id: "chart-corr", role: "img", "aria-label": "Correlation heatmap between features" }));
  heat($("#chart-corr"), { z: s.correlation.matrix, x: s.correlation.features, y: s.correlation.features, colorbarTitle: "r", hoverLabel: "correlation", filename: `dimenlab-${s.id}-correlation` });
}

function renderPane(paneId) {
  const s = S.summary;
  if (paneId === "pane-preview") renderPreview();
  else if (!S.drawn.has(paneId)) {
    ({ "pane-images": renderImages, "pane-stats": renderStats, "pane-dist": renderDist, "pane-corr": renderCorr, "pane-overview": renderOverview })[paneId]?.(s);
    S.drawn.add(paneId);
  }
}

// ---------------------------------------------------------------------- loading
async function load() {
  const seq = ++S.seq;
  clear($("#ds-error"));
  $("#ds-main").style.opacity = "0.6";
  try {
    const res = await apiGet(`/api/datasets/${encodeURIComponent(S.dataset)}/summary?${currentArgs()}`);
    if (seq !== S.seq) return;
    S.summary = res.data;
    S.drawn.clear();
    S.previewFor = null;
    $("#ds-sub").textContent = `${S.summary.name}, ${fmt.int(S.summary.rows_in_view)} rows in view`;
    $("#tab-images").hidden = !S.summary.is_image;
    $("#tab-corr").hidden = false;
    const active = $$('[role="tab"]', $("#ds-tabs")).find((t) => t.getAttribute("aria-selected") === "true");
    if (active.hidden) $("#tab-overview").click();
    renderPane("pane-overview");
    const open = $$('[role="tabpanel"]').find((p) => !p.hidden);
    if (open && open.id !== "pane-overview") renderPane(open.id);
    resizeAll($("#ds-main"));
  } catch (err) {
    if (seq !== S.seq) return;
    clear($("#ds-error")).append(errorNotice(err, { onRetry: load }));
  } finally {
    if (seq === S.seq) $("#ds-main").style.opacity = "";
  }
}
const loadSoon = debounce(load, 250);

function buildClassChips(info, names) {
  const wrap = clear($("#class-chips"));
  S.classes = null;
  if (!names || !names.length) { wrap.append(h("span", { class: "small muted", text: "This dataset has no class labels." })); $("#class-hint").textContent = ""; return; }
  const ordinal = ["swiss_roll", "s_curve"].includes(info.id);
  names.forEach((name, i) => {
    const input = h("input", { type: "checkbox", value: String(i), checked: true });
    input.addEventListener("change", () => {
      const on = $$("input:checked", wrap).map((x) => Number(x.value));
      if (!on.length) { input.checked = true; return; }   // never allow an empty selection
      S.classes = on.length === names.length ? null : on;
      $("#class-hint").textContent = S.classes ? `${on.length} of ${names.length} selected` : "all selected";
      loadSoon();
    });
    wrap.append(h("label", { class: "chip" }, input, h("span", { class: "swatch", style: `background:${classColor(i, ordinal)}` }), name));
  });
  $("#class-hint").textContent = "all selected";
}

async function changeDataset(id) {
  S.dataset = id;
  const info = S.info.find((d) => d.id === id);
  const rows = info.id === "fashion_mnist" ? (info.rows ?? 5000) : info.rows;
  sampleEl.max = String(Math.min(MAX_SAMPLE, rows));
  if (Number(sampleEl.value) > Number(sampleEl.max)) sampleEl.value = sampleEl.max;
  $("#out-sample").textContent = fmt.int(sampleEl.value);
  $("#hint-sample").textContent = `${info.name} has ${fmt.int(rows)} rows${info.id === "fashion_mnist" ? " bundled with this app" : ""}. The view is a seeded, class-balanced sample.`;
  // class names come from a tiny summary request (cheap, cached server-side)
  const meta = (await apiGet(`/api/datasets/${encodeURIComponent(id)}/summary?sample=10&seed=42`)).data;
  buildClassChips(info, meta.class_names);
  load();
}

$("#ds-dl-summary")?.addEventListener("click", () => {
  if (!S.summary) return toast("Dataset summary not loaded yet.", "warn");
  downloadJson({ ...S.summary, sample_images: undefined, class_mean_images: undefined }, buildFilename("Dataset", `${S.summary.id}_Summary`, "", "json"));
  toast("Saved dataset summary JSON.", "success");
});
$("#ds-dl-preview")?.addEventListener("click", async () => {
  try {
    const q = currentArgs(); q.set("sample", String(Math.min(Number(sampleEl.value), 100)));
    const d = (await apiGet(`/api/datasets/${encodeURIComponent(S.dataset)}/preview?${q}`)).data;
    downloadCsv(d.columns, d.rows, buildFilename("Dataset", `${S.dataset}_Preview`, `${d.rows.length}rows`, "csv"));
    toast(`Saved ${d.rows.length}-row preview CSV.`, "success");
  } catch (err) {
    toast(err?.message || "Could not export preview CSV.", "error");
  }
});

(async () => {
  try {
    S.info = await datasetInfo();
    sampleEl.addEventListener("input", () => { $("#out-sample").textContent = fmt.int(sampleEl.value); loadSoon(); });
    $("#f-seed").addEventListener("change", loadSoon);
    $("#f-dataset").addEventListener("change", (e) => changeDataset(e.target.value));
    form.addEventListener("submit", (e) => e.preventDefault());
    await changeDataset($("#f-dataset").value);
  } catch (err) {
    clear($("#ds-error")).append(errorNotice(err));
  }
})();
