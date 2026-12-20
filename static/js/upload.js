/* Custom CSV analysis. The File object stays in browser memory; it is sent to the server only for the
   preview and the run, and the server processes it in memory without storing or logging it. */

import { $, $$, clear, config, errorNotice, exportBar, fmt, h, icon, kpiStrip, kvList, resultBar, table, toast } from "./app.js";
import { apiPost, downloadFullPcaCsv, labRequest } from "./api.js";
import { bar, lines } from "./charts.js";
import { ScatterPanel } from "./scatterpanel.js";
import { naKpis, paramRows, pcaKpis, scatterArgs, tsneKpis, umapKpis } from "./results.js";

const S = { file: null, report: null, seq: 0, result: null, lastJobParams: null, running: false };
const form = $("#run-form");
const panel = new ScatterPanel($("#scatter"));

const LIMITS = {
  bytes: config.max_upload_bytes ?? 2 * 1024 * 1024, rows: config.max_upload_rows ?? 2000, features: config.max_upload_features ?? 1000,
  pca: config.max_pca_samples ?? 2000, tsne: config.max_tsne_samples ?? 500, umap: config.max_umap_samples ?? 1000,
};
const ALGO_LABEL = { pca: "PCA", tsne: "t-SNE", umap: "UMAP" };

$("#limits-line").textContent = `CSV only, up to ${(LIMITS.bytes / 1048576).toFixed(0)} MB, ${fmt.int(LIMITS.rows)} rows and ${fmt.int(LIMITS.features)} numeric features`;

// -------------------------------------------------------------- file intake
const dz = $("#dropzone"), input = $("#f-file");
["dragenter", "dragover"].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.add("drag"); }));
["dragleave", "drop"].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.remove("drag"); }));
dz.addEventListener("drop", (e) => {
  const files = [...(e.dataTransfer?.files || [])];
  if (files.length > 1) toast("Only one file at a time. Using the first one.", "warn");
  if (files[0]) intake(files[0]);
});
input.addEventListener("change", () => { if (input.files[0]) intake(input.files[0]); });

function fileProblem(f) {
  if (!/\.csv$/i.test(f.name)) return "Only .csv files are accepted. Export your sheet as CSV (comma separated, UTF-8) first.";
  if (f.size === 0) return "That file is empty.";
  if (f.size > LIMITS.bytes) return `That file is ${(f.size / 1048576).toFixed(1)} MB; the limit is ${(LIMITS.bytes / 1048576).toFixed(0)} MB. Remove rows or columns and try again.`;
  return null;
}

async function intake(file) {
  clear($("#up-error"));
  const problem = fileProblem(file);
  if (problem) { reset(false); clear($("#up-error")).append(errorNotice(new Error(problem))); toast(problem, "error"); return; }
  const seq = ++S.seq;
  S.file = file; S.result = null;
  $("#up-results").hidden = true;
  $("#file-status").textContent = `Reading ${file.name} (${(file.size / 1024).toFixed(1)} KB)...`;
  try {
    const fd = new FormData();
    fd.append("file", file, file.name);
    const res = await apiPost("/api/upload/preview", fd);
    if (seq !== S.seq) return;
    S.report = res.data;
    $("#file-status").textContent = `${file.name}: ${fmt.int(res.data.rows)} rows, ${fmt.int(res.data.columns)} columns. Held in your browser; it is sent to the server only when you press Run.`;
    renderInspect(res.data, res.warnings || []);
    buildForm(res.data);
  } catch (err) {
    if (seq !== S.seq) return;
    reset(false);
    clear($("#up-error")).append(errorNotice(err));
    toast(err.message, "error");
  }
}

function reset(clearInput = true) {
  S.file = null; S.report = null; S.result = null; S.lastJobParams = null; S.seq++;
  if (clearInput) input.value = "";
  $("#file-status").textContent = "";
  $("#inspect-panel").hidden = true; form.hidden = true; $("#up-results").hidden = true;
}
$("#clear-btn").addEventListener("click", () => { reset(); clear($("#up-error")); toast("File removed from the page.", "info"); });

// ------------------------------------------------------------------ inspect
function renderInspect(r, warnings) {
  $("#inspect-panel").hidden = false;
  $("#inspect-sub").textContent = S.file.name;
  const cols = r.column_info;
  const constants = cols.filter((c) => c.constant && c.numeric).length;
  kpiStrip($("#inspect-kpis"), [
    { label: "Rows", value: fmt.int(r.rows), note: `limit ${fmt.int(r.limits.max_rows)}` },
    { label: "Columns", value: fmt.int(r.columns) },
    { label: "Numeric columns", value: fmt.int(r.numeric_columns.length), note: "usable as features" },
    { label: "Missing values", value: fmt.int(r.total_missing), note: r.total_missing ? "median-imputed per feature" : "none" },
    { label: "Constant numeric columns", value: fmt.int(constants), note: constants ? "removed automatically" : "none" },
  ]);
  clear($("#inspect-warnings")).append(...warnings.map((w) => h("div", { class: "notice warn", style: "margin-bottom:8px" }, icon("alert"), h("div", {}, h("p", { text: w })))));
  const yn = (v) => (v ? "yes" : "");
  clear($("#column-table")).append(table(["Column", "Type", "Missing", "Infinite", "Unique", "Constant"],
    cols.map((c) => [c.name, c.numeric ? "numeric" : "text", String(c.missing), c.numeric ? String(c.infinite) : "N/A", String(c.unique), yn(c.constant)]), { rightFrom: 2 }));
  clear($("#preview-table")).append(table(r.preview.columns, r.preview.rows.map((row) => row.map((v) => (v === null ? "N/A" : v))), { rightFrom: r.preview.columns.length }));
}

// --------------------------------------------------------------------- form
const selected = () => $$("#feature-chips input:checked").map((i) => i.value);
const algo = () => $$('input[name="algo"]').find((r) => r.checked).value;

function rowsUsed(a = algo()) { return Math.min(S.report.rows, LIMITS[a]); }

function buildForm(r) {
  form.hidden = false;
  const cols = r.column_info;
  const labelSel = $("#f-label"), idSel = $("#f-idcol");
  const candidates = cols.filter((c) => c.label_candidate);
  clear(labelSel).append(h("option", { value: "", text: "None" }), ...candidates.map((c) => h("option", { value: c.name, text: `${c.name} (${c.unique} values)` })),
    ...cols.filter((c) => !c.label_candidate).map((c) => h("option", { value: c.name, text: `${c.name} (${c.unique} values, unlikely label)` })));
  clear(idSel).append(h("option", { value: "", text: "None (use row numbers)" }), ...cols.map((c) => h("option", { value: c.name, text: c.name })));
  // Best guess only; both menus stay editable. A named match wins, otherwise a lone text column with a few distinct values.
  const textCandidates = candidates.filter((c) => !c.numeric);
  const guess = candidates.find((c) => /^(label|class|target|species|category|type|diagnosis|quality|y)$/i.test(c.name)) || (textCandidates.length === 1 ? textCandidates[0] : null);
  labelSel.value = guess ? guess.name : "";
  const idGuess = cols.find((c) => c.name !== labelSel.value && (/^(id|row_id|index|name|sample)$/i.test(c.name) || !c.numeric) && c.unique === r.rows && c.missing === 0);
  idSel.value = idGuess ? idGuess.name : "";

  clear($("#feature-chips")).append(...cols.filter((c) => c.numeric).map((c) => {
    const box = h("input", { type: "checkbox", value: c.name, checked: !c.constant && c.unique > 0 });
    box.addEventListener("change", syncHints);
    return h("label", { class: "chip", title: c.constant ? "Constant column: it carries no information and is removed by preprocessing." : "" }, box, c.name.length > 28 ? `${c.name.slice(0, 27)}...` : c.name);
  }));
  const umapOk = !!config.umap_available;
  const umapRadio = $('input[value="umap"]', form);
  umapRadio.disabled = !umapOk;
  $("#algo-umap-label").title = umapOk ? "" : "UMAP is optional and is not installed on this server.";
  syncFeatureAvailability();
  setAlgo("pca");
}

/** The label and id columns can never also be features. */
function syncFeatureAvailability() {
  const taken = new Set([$("#f-label").value, $("#f-idcol").value].filter(Boolean));
  $$("#feature-chips input").forEach((box) => {
    if (taken.has(box.value)) box.checked = false;
    box.disabled = taken.has(box.value);
    box.parentElement.style.opacity = box.disabled ? "0.45" : "";
  });
  syncHints();
}
$("#f-label").addEventListener("change", syncFeatureAvailability);
$("#f-idcol").addEventListener("change", syncFeatureAvailability);
$("#feat-all").addEventListener("click", () => { $$("#feature-chips input:not(:disabled)").forEach((b) => { b.checked = true; }); syncHints(); });
$("#feat-none").addEventListener("click", () => { $$("#feature-chips input").forEach((b) => { b.checked = false; }); syncHints(); });
$$('input[name="algo"]').forEach((r) => r.addEventListener("change", () => r.checked && setAlgo(r.value)));

function setAlgo(a) {
  $$('input[name="algo"]').forEach((r) => { r.checked = r.value === a; });
  $$("#params-grid [data-for]").forEach((f) => { f.hidden = !f.dataset.for.split(" ").includes(a); });
  const hints = {
    pca: "Linear projection. Reports explained variance and reconstruction error.",
    tsne: `Non-linear, for looking at local neighbourhoods. Uses at most ${fmt.int(LIMITS.tsne)} rows on this server. Cluster sizes and gaps are not measurements.`,
    umap: `Non-linear (optional package). Uses at most ${fmt.int(LIMITS.umap)} rows on this server.`,
  };
  $("#algo-hint").textContent = hints[a];
  syncHints();
}

function syncHints() {
  if (!S.report) return;
  const n = rowsUsed(), nf = selected().length, total = S.report.rows;
  $("#feat-count").textContent = `${nf} selected`;
  $("#rows-hint").textContent = total > n
    ? `Your file has ${fmt.int(total)} rows. ${ALGO_LABEL[algo()]} will use ${fmt.int(n)} of them (a fixed-seed random sample, stratified by label when there is one) because of this server's limit.`
    : `${ALGO_LABEL[algo()]} will use all ${fmt.int(total)} rows.`;
  const k = form.elements.pca_k;
  k.max = String(Math.max(2, Math.min(nf || 2, n - 1, LIMITS.features)));
  if (Number(k.value) > Number(k.max) || !k.dataset.touched) k.value = String(Math.min(10, Number(k.max)));
  const p = form.elements.perplexity;
  if (!p.dataset.touched) p.value = String(Math.max(2, Math.min(30, Math.floor((n - 1) / 3))));
  const nn = form.elements.n_neighbors;
  if (!nn.dataset.touched) nn.value = String(Math.max(2, Math.min(15, n - 1)));
  $("#err-features").hidden = true;
}
["pca_k", "perplexity", "n_neighbors"].forEach((name) => form.elements[name].addEventListener("input", (e) => { e.target.dataset.touched = "1"; }));

// ------------------------------------------------------------------- run
function numberField(name, label, min, max) {
  const el = form.elements[name], v = Number(el.value);
  if (el.value === "" || !Number.isFinite(v) || v < min || v > max) throw new Error(`${label} must be a number from ${min} to ${max}.`);
  return v;
}

function collect() {
  const a = algo(), feats = selected(), n = rowsUsed(a);
  if (feats.length < 2) { const e = $("#err-features"); e.textContent = "Select at least 2 numeric feature columns."; e.hidden = false; throw new Error("Select at least 2 numeric feature columns."); }
  if (feats.length > LIMITS.features) throw new Error(`${feats.length} features selected; the limit is ${fmt.int(LIMITS.features)}.`);
  const dims = Number(form.elements.n_components.value);
  const p = {
    dataset: "custom", label_column: form.elements.label_column.value || null, id_column: form.elements.id_column.value || null,
    feature_columns: feats, scaling: form.elements.scaling.value, seed: numberField("seed", "Seed", 0, 2147483647), sample_size: n,
  };
  if (a === "pca") {
    const k = numberField("pca_k", "PCA components", 2, 200);
    if (k > Math.min(feats.length, n)) throw new Error(`PCA components (${k}) cannot exceed the number of features (${feats.length}) or rows used (${n}).`);
    if (k < dims) throw new Error(`A ${dims}D plot needs at least ${dims} components.`);
    Object.assign(p, { n_components: k, viz_dims: dims, drop_duplicates: form.elements.drop_duplicates.checked });
  } else if (a === "tsne") {
    if (n < 10) throw new Error("t-SNE needs at least 10 rows.");
    const perp = numberField("perplexity", "Perplexity", 2, 1000);
    if (perp >= n) throw new Error(`Perplexity (${perp}) must be smaller than the number of rows used (${n}).`);
    Object.assign(p, { perplexity: perp, max_iter: numberField("max_iter", "Max iterations", config.min_tsne_iter ?? 300, config.max_tsne_iter ?? 750), n_components: dims, init: "pca", learning_rate: "auto", pca_preprocess: feats.length > 50, pca_components: 50, drop_duplicates: form.elements.drop_duplicates.checked });
  } else {
    if (n < 10) throw new Error("UMAP needs at least 10 rows.");
    const nn = numberField("n_neighbors", "Neighbours", 2, 200);
    if (nn >= n) throw new Error(`Neighbours (${nn}) must be smaller than the number of rows used (${n}).`);
    Object.assign(p, { n_neighbors: nn, min_dist: numberField("min_dist", "Minimum distance", 0, 1), metric: "euclidean", n_components: dims });
  }
  return { a, p };
}

const KPIS = { pca: pcaKpis, tsne: tsneKpis, umap: umapKpis };

function setBusy(on) {
  S.running = on;
  const b = $("#run-btn");
  b.disabled = on;
  clear(b).append(...(on ? [h("span", { class: "spinner" }), "Running..."] : [icon("play"), "Run analysis"]));
}

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  if (S.running || !S.file) return;
  clear($("#up-error"));
  let job;
  try { job = collect(); } catch (err) { clear($("#up-error")).append(errorNotice(err)); toast(err.message, "error"); return; }
  setBusy(true);
  try {
    const res = await labRequest(`/api/reduce/${job.a}`, job.p, S.file);
    S.lastJobParams = { ...job.p };
    render(res.data, res.metadata, res.warnings || []);
    toast(`${ALGO_LABEL[job.a]} finished in ${fmt.sec(res.data.timing?.total_seconds)}.`, "success");
  } catch (err) {
    clear($("#up-error")).append(errorNotice(err, { onRetry: () => form.requestSubmit() }));
    toast(err.message, "error");
  } finally { setBusy(false); }
});

function render(r, meta, warnings) {
  S.result = r;
  $("#up-results").hidden = false;
  resultBar($("#resultbar"), r, meta);
  $("#resultbar").append(...warnings.map((w) => h("div", { class: "notice warn", style: "margin-top:8px" }, icon("alert"), h("div", {}, h("p", { text: w })))));
  kpiStrip($("#kpis"), KPIS[r.algorithm](r));
  const na = naKpis(r);
  $("#na-panel").hidden = !na;
  if (na) kpiStrip($("#na"), na);
  const name = ALGO_LABEL[r.algorithm];
  panel.set(scatterArgs(r, { custom: true, datasetId: "custom", filename: `dimenlab-${r.algorithm}-uploaded-csv`,
    caption: `${name} of ${fmt.int(r.metrics.samples_processed)} rows from ${S.file.name}. ${r.points.labels ? "Colours are the label column's categories." : "No label column was used, so points are one colour."} Click a point for its row id${r.points.labels ? ", label" : ""} and coordinates.` }));

  const vc = $("#variance-charts");
  vc.hidden = r.algorithm !== "pca";
  if (r.algorithm === "pca") {
    const ratio = r.variance.explained_variance_ratio.slice(0, r.dimensions.output);
    const x = ratio.map((_, i) => `PC${i + 1}`);
    bar($("#chart-var-bar"), { x, y: ratio.map((v) => v * 100), xTitle: "Component", yTitle: "Explained variance (%)", hoverFmt: "%{y:.2f}%", filename: "dimenlab-uploaded-variance" });
    let acc = 0;
    const cum = ratio.map((v) => (acc += v) * 100);
    lines($("#chart-var-cum"), { series: [{ name: "Cumulative", x: ratio.map((_, i) => i + 1), y: cum }], xTitle: "Components kept", yTitle: "Cumulative variance (%)", yRange: [0, 100.5], legend: false, filename: "dimenlab-uploaded-cumulative" });
    $("#chart-var-bar-caption").textContent = `First ${ratio.length} component${ratio.length === 1 ? "" : "s"}.`;
    $("#chart-var-cum-caption").textContent = `${cum[cum.length - 1].toFixed(2)}% of variance kept with ${ratio.length} components.`;
  }
  clear($("#prep")).append(kvList(paramRows(r)));
  clear($("#notes")).append(...(r.notes || []).map((n) => h("li", { text: n })));
  exportBar($("#exports"), () => S.result, r.algorithm === "pca"
    ? ["pca_full_csv", "embedding_csv", "variance_csv", "config_json", "metrics_json", "metrics_csv", "report"]
    : ["embedding_csv", "config_json", "metrics_json", "metrics_csv", "report"],
  r.algorithm === "pca" ? {
    pca_full_csv: {
      label: `Full reduced dataset (${fmt.int(r.dimensions.output)} PCs, CSV)`,
      run: () => downloadFullPcaCsv(S.lastJobParams, S.file),
    },
  } : {});
  $("#up-results").scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth", block: "start" });
}
