/* Live Image Compression Studio v2.0.0 controller.
   Supports:
   1. SVD & Fashion-MNIST PCA Studio + Automatic Rank Advisor
   2. Multi-Rank Comparison Gallery (single SVD reused + 5 Plotly charts + sync slider/zoom)
   3. Fair PCA vs SVD Comparison (identical 28x28 grayscale grid + matched storage budget)
   4. Target File Size Codec Compression (JPEG/WebP binary search + optional resize consent)
   5. Lightweight Image Utilities (format convert, grayscale, resize, EXIF orient, metadata strip)
   Plus deterministic interpretation cards and metadata-only localStorage experiment history. */

import { $, $$, clear, config, errorNotice, exportBar, fmt, h, icon, initTabs, kpiStrip, resultBar, table, toast } from "./app.js";
import { apiGet, apiPost, dataUriToBlob, downloadCompressedNpz, saveBlob } from "./api.js";
import { bar, lines, resizeAll, seriesColor } from "./charts.js";
import { addHistory, renderHistoryPanel, renderInterpretation } from "./history.js";
import { buildFilename, downloadClientZip, downloadDataUri } from "./downloads.js";

const MAX_BYTES = config.max_image_upload_bytes ?? 4 * 1024 * 1024;
const MAX_DIM = config.max_image_dimension ?? 512;
const MAX_SVD_CAP = config.max_svd_rank ?? 512;
const ALLOWED_EXT = /\.(jpe?g|jpe|jfif|pjpeg|pjp|mpo|png|apng|webp|avifs?|gif|bmp|dib|tiff?|ico|cur|p[pgbn]m|pfm|tga|icb|vda|vst|pcx|dcx|qoi|jp2|j2[ck]|jpc|jpf|jpx|dds|sgi|bw|rgba?|ras|xbm|xpm|icns|psd|hei[cf]|hif)$/i;
const SVG_EXT = /\.svgz?$/i;

const MODE_DEFAULT_ENERGY = { max_compression: "85", balanced: "95", max_quality: "99" };

const S = {
  file: null,
  sampleId: null,
  sourceUrl: null,
  sourceIsBlob: false,
  sourceName: "",
  origW: 0,
  origH: 0,
  procW: 0,
  procH: 0,
  origBytes: 0,
  isGray: null,
  method: "svd",
  rankMode: "manual",
  result: null,
  gallery: null,
  targetResult: null,
  utilResult: null,
  samples: [],
  running: false,
  lastJob: null,
};

const el = {
  form: $("#ic-form"),
  dropzone: $("#ic-dropzone"),
  fileInput: $("#ic-file"),
  browseBtn: $("#ic-browse-btn"),
  fileErr: $("#ic-file-err"),
  previewCard: $("#ic-preview-card"),
  sourcePreview: $("#ic-source-preview"),
  sourceName: $("#ic-source-name"),
  sourceDims: $("#ic-source-dims"),
  sourceSize: $("#ic-source-size"),
  resizeNotice: $("#ic-resize-notice"),
  advisorBox: $("#ic-advisor-box"),
  energyWrap: $("#ic-energy-target-wrap"),
  energySel: $("#ic-energy-target"),
  advisorRes: $("#ic-advisor-result"),
  fashionOpts: $("#ic-fashion-opts"),
  aspectPad: $("#ic-aspect-pad"),
  invert: $("#ic-invert"),
  rankField: $("#ic-rank-field"),
  presetsField: $("#ic-presets-field"),
  rankLabel: $("#ic-rank-label"),
  rankRange: $("#ic-rank"),
  rankOut: $("#ic-rank-out"),
  rankNum: $("#ic-rank-num"),
  rankEst: $("#ic-rank-estimate"),
  rankHint: $("#ic-rank-hint"),
  processBtn: $("#ic-process-btn"),
  resetBtn: $("#ic-reset-btn"),
  samplesBox: $("#ic-samples"),
  progress: $("#ic-progress"),
  progressText: $("#ic-progress-text"),
  errorSlot: $("#ic-error"),
  emptySlot: $("#ic-empty"),
  output: $("#ic-output"),
  baStage: $("#ic-ba-stage"),
  baClip: $("#ic-ba-clip"),
  baDivider: $("#ic-ba-divider"),
  baRange: $("#ic-ba-range"),
  baOut: $("#ic-ba-out"),
  zoomLeft: $("#ic-zoom-left"),
  zoomRight: $("#ic-zoom-right"),
  zoomOrig: $("#ic-zoom-orig"),
  zoomRecon: $("#ic-zoom-recon"),
  zoomPix: $("#ic-zoom-pixelated"),
};

function fmtMaxMb(bytes) {
  const mb = bytes / 1048576;
  return Number.isInteger(mb) ? String(mb) : mb.toFixed(1);
}
$("#ic-upload-limits").textContent = `JPG, PNG, WebP, AVIF, GIF, BMP, TIFF, ICO, etc. · max ${fmtMaxMb(MAX_BYTES)} MB`;

function fmtBytes(b) {
  if (b === null || b === undefined || !Number.isFinite(Number(b))) return "N/A";
  const n = Number(b);
  if (n < 1024) return `${fmt.int(n)} B`;
  if (n < 1048576) return `${(n / 1024).toFixed(1)} KB`;
  return `${(n / 1048576).toFixed(2)} MB`;
}

// ------------------------------------------------------------------ history
const historyCtrl = renderHistoryPanel($("#ic-history"), {
  onRestore: (entry) => {
    const p = entry.params || {};
    if (entry.algorithm === "image_compression" && (p.method === "svd" || p.method === "fashion_pca")) {
      const radio = $(`input[name="method"][value="${p.method}"]`, el.form);
      if (radio) radio.checked = true;
      setRankMode(p.mode || "manual");
      if (p.target_energy) el.energySel.value = String(p.target_energy);
      syncMethodUI();
      if (p.rank) setRank(p.rank);
      $("#tab-mode-single").click();
      toast("Restored Studio parameters from local history.", "info");
    } else if (entry.algorithm === "target_file_size") {
      if (p.target_bytes) $("#tgt-kb").value = String(Math.round(p.target_bytes / 1024));
      if (p.output_format) $("#tgt-fmt").value = p.output_format;
      if (typeof p.allow_resize === "boolean") $("#tgt-allow-resize").checked = p.allow_resize;
      $("#tab-mode-target").click();
      toast("Restored Target File Size parameters from local history.", "info");
    } else if (entry.algorithm === "pca_vs_svd") {
      if (p.k_pca) { $("#cmp-kpca").value = String(p.k_pca); $("#cmp-kpca-out").textContent = String(p.k_pca); }
      if (p.r_svd) { $("#cmp-rsvd").value = String(p.r_svd); $("#cmp-rsvd-out").textContent = String(p.r_svd); }
      $("#tab-mode-compare").click();
      toast("Restored PCA vs SVD parameters from local history.", "info");
    } else {
      toast("Parameters restored where applicable.", "info");
    }
  },
});

// ------------------------------------------------------------------ tabs
const studioTabs = initTabs($("#studio-mode-tabs"), () => {
  resizeAll(document);
});
initTabs($("#ic-view-tabs"), () => { if (S.result) resizeAll(el.output); });

// ------------------------------------------------------------------ shared source handling
function revokePreview() {
  if (S.sourceIsBlob && S.sourceUrl) URL.revokeObjectURL(S.sourceUrl);
  S.sourceUrl = null;
  S.sourceIsBlob = false;
}

function computeProcessedDims(w, h) {
  if (!w || !h) return { pw: MAX_DIM, ph: MAX_DIM };
  const scale = Math.min(1, MAX_DIM / Math.max(w, h));
  return { pw: Math.max(1, Math.round(w * scale)), ph: Math.max(1, Math.round(h * scale)) };
}

function maxRankForCurrent() {
  if (S.method === "fashion_pca") return Math.min(200, MAX_SVD_CAP);
  if (S.procW > 0 && S.procH > 0) return Math.max(1, Math.min(S.procW, S.procH, MAX_SVD_CAP));
  return MAX_SVD_CAP;
}

function setRank(val) {
  const mx = maxRankForCurrent();
  const k = Math.min(mx, Math.max(1, Math.round(Number(val) || 1)));
  el.rankRange.max = String(mx);
  el.rankNum.max = String(mx);
  el.rankRange.value = String(k);
  el.rankNum.value = String(k);
  el.rankOut.textContent = String(k);
  updateRankEstimate(k, mx);
  syncPresetHighlight(k, mx);
}

function setRankMode(mode) {
  S.rankMode = mode;
  $$("#ic-mode-btns .advisor-mode-btn").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.mode === mode)));
  const isAuto = mode !== "manual";
  el.energyWrap.hidden = !isAuto;
  el.rankField.hidden = isAuto;
  el.presetsField.hidden = isAuto;
  if (isAuto && MODE_DEFAULT_ENERGY[mode]) {
    el.energySel.value = MODE_DEFAULT_ENERGY[mode];
  }
  if (!isAuto) el.advisorRes.hidden = true;
}

$$("#ic-mode-btns .advisor-mode-btn").forEach((b) => {
  b.addEventListener("click", () => setRankMode(b.dataset.mode));
});

function updateRankEstimate(k, mx) {
  if (S.method === "fashion_pca") {
    const pct = ((1 - k / 784) * 100).toFixed(1);
    el.rankEst.textContent = `${k} / 784 features (${pct}% fewer scalars)`;
    el.rankHint.textContent = "Reuses the fitted 200-component Fashion-MNIST PCA model. Runs when you click Process Image.";
    return;
  }
  if (S.procW > 0 && S.procH > 0) {
    const origS = S.procH * S.procW;
    const lrS = k * (S.procH + S.procW + 1);
    const ratio = origS / lrS;
    const chNote = S.isGray === true ? "gray" : S.isGray === false ? "RGB" : "per channel";
    el.rankEst.textContent = lrS < origS
      ? `est. ${ratio.toFixed(2)}× fewer scalars (${chNote})`
      : `larger than original (+${((lrS / origS - 1) * 100).toFixed(0)}% scalars)`;
    el.rankHint.textContent = `Max rank for ${S.procW}×${S.procH} px is ${mx}. Processing runs only when you click Process Image.`;
  } else {
    el.rankEst.textContent = `max ${mx}`;
    el.rankHint.textContent = "Adjust freely — processing runs only when you click Process Image.";
  }
}

function presetValues(mx) {
  if (S.method === "fashion_pca") {
    return { low: Math.min(10, mx), medium: Math.min(50, mx), high: Math.min(120, mx), full: mx };
  }
  return {
    low: Math.max(1, Math.round(mx * 0.04)),
    medium: Math.max(2, Math.round(mx * 0.14)),
    high: Math.max(3, Math.round(mx * 0.35)),
    full: mx,
  };
}

function syncPresetHighlight(k, mx) {
  const pv = presetValues(mx);
  $$("#ic-presets .kbtn").forEach((b) => {
    const target = pv[b.dataset.preset];
    b.setAttribute("aria-pressed", String(target === k));
    const base = { low: "Low", medium: "Medium", high: "High", full: "Full" }[b.dataset.preset];
    b.textContent = `${base} (${target})`;
  });
}

function updateResizeNotice() {
  if (!S.origW || !S.origH) { el.resizeNotice.hidden = true; return; }
  if (S.method === "fashion_pca") {
    clear(el.resizeNotice).append(
      h("p", {}, h("strong", { text: "Fashion-MNIST PCA input: " }),
        `your ${fmt.int(S.origW)} × ${fmt.int(S.origH)} px image will be converted to grayscale and resized to 28 × 28 px (784 features).`)
    );
    el.resizeNotice.hidden = false;
    return;
  }
  if (Math.max(S.origW, S.origH) > MAX_DIM) {
    clear(el.resizeNotice).append(
      h("p", {}, h("strong", { text: "Image exceeds safe SVD limit: " }),
        `${fmt.int(S.origW)} × ${fmt.int(S.origH)} px will be proportionally resized to ${fmt.int(S.procW)} × ${fmt.int(S.procH)} px for SVD (Target File Size & Utilities preserve full resolution).`)
    );
    el.resizeNotice.hidden = false;
  } else {
    el.resizeNotice.hidden = true;
  }
}

function syncMethodUI() {
  const checked = $$('input[name="method"]', el.form).find((r) => r.checked);
  S.method = checked ? checked.value : "svd";
  const isFashion = S.method === "fashion_pca";
  el.fashionOpts.hidden = !isFashion;
  el.advisorBox.hidden = isFashion;
  if (isFashion) {
    el.rankField.hidden = false;
    el.presetsField.hidden = false;
  } else {
    setRankMode(S.rankMode);
  }
  el.rankLabel.textContent = isFashion ? "Principal components (k)" : "Compression rank (k)";
  setRank(Math.min(Number(el.rankRange.value) || 50, maxRankForCurrent()));
  updateResizeNotice();
}

function highlightSampleCard(id) {
  $$(".sample-card", el.samplesBox).forEach((card) => card.setAttribute("aria-pressed", String(card.dataset.sampleId === id)));
}

function showSourcePreview({ url, isBlob, name, w, h, bytes, modeText }) {
  revokePreview();
  S.sourceUrl = url;
  S.sourceIsBlob = isBlob;
  S.sourceName = name;
  S.origW = w;
  S.origH = h;
  const { pw, ph } = computeProcessedDims(w, h);
  S.procW = pw;
  S.procH = ph;
  S.origBytes = bytes;
  S.isGray = modeText === "L";

  el.sourcePreview.src = url;
  el.sourcePreview.hidden = false;
  el.sourceName.textContent = name;
  el.sourceDims.textContent = `${fmt.int(w)} × ${fmt.int(h)} px${modeText ? ` · ${modeText}` : ""}`;
  el.sourceSize.textContent = fmtBytes(bytes);
  el.previewCard.hidden = false;
  el.fileErr.hidden = true;
  updateResizeNotice();
  const mx = maxRankForCurrent();
  const currentK = Number(el.rankRange.value) || 50;
  setRank(currentK > mx ? Math.min(50, mx) : currentK);
}

function validateLocalFile(f) {
  const dot = f.name.lastIndexOf(".");
  const hasExt = dot > 0 && dot < f.name.length - 1;
  if (hasExt && SVG_EXT.test(f.name)) return "SVG is a vector XML format and cannot be processed as a pixel matrix. Export it as PNG, WebP or JPG first.";
  if (hasExt && !ALLOWED_EXT.test(f.name)) return "Unsupported file extension. Upload a raster image (JPG, PNG, WebP, AVIF, GIF, BMP, TIFF, ICO, PPM, TGA, PCX, QOI, JPEG 2000, etc.).";
  if (f.size === 0) return "That image file is empty.";
  if (f.size > MAX_BYTES) return `Image is ${(f.size / 1048576).toFixed(2)} MB; the limit is ${fmtMaxMb(MAX_BYTES)} MB.`;
  return null;
}

function handleFile(file) {
  clear(el.errorSlot);
  const problem = validateLocalFile(file);
  if (problem) {
    el.fileErr.textContent = problem;
    el.fileErr.hidden = false;
    toast(problem, "error");
    return;
  }
  const objUrl = URL.createObjectURL(file);
  const probe = new Image();
  probe.onload = () => {
    S.file = file;
    S.sampleId = null;
    highlightSampleCard(null);
    showSourcePreview({ url: objUrl, isBlob: true, name: file.name, w: probe.naturalWidth, h: probe.naturalHeight, bytes: file.size, modeText: "" });
    S.isGray = null;
    toast(`Loaded ${file.name} (${fmt.int(probe.naturalWidth)}×${fmt.int(probe.naturalHeight)} px).`, "info");
  };
  probe.onerror = () => {
    URL.revokeObjectURL(objUrl);
    revokePreview();
    S.file = file;
    S.sampleId = null;
    S.origW = S.origH = S.procW = S.procH = 0;
    S.origBytes = file.size;
    S.isGray = null;
    S.sourceName = file.name;
    highlightSampleCard(null);
    el.sourcePreview.removeAttribute("src");
    el.sourcePreview.hidden = true;
    el.sourceName.textContent = file.name;
    el.sourceDims.textContent = "Server decode pending (no native browser preview)";
    el.sourceSize.textContent = fmtBytes(file.size);
    el.previewCard.hidden = false;
    el.fileErr.hidden = true;
    updateResizeNotice();
    toast(`Selected ${file.name}. Click Process Image to decode it safely on the server.`, "info");
  };
  probe.src = objUrl;
}

el.browseBtn.addEventListener("click", () => el.fileInput.click());
el.fileInput.addEventListener("change", () => { if (el.fileInput.files[0]) handleFile(el.fileInput.files[0]); });
["dragenter", "dragover"].forEach((ev) => el.dropzone.addEventListener(ev, (e) => { e.preventDefault(); el.dropzone.classList.add("drag"); }));
["dragleave", "drop"].forEach((ev) => el.dropzone.addEventListener(ev, (e) => { e.preventDefault(); el.dropzone.classList.remove("drag"); }));
el.dropzone.addEventListener("drop", (e) => {
  const files = [...(e.dataTransfer?.files || [])];
  if (files.length > 1) toast("Only one image at a time. Using the first one.", "warn");
  if (files[0]) handleFile(files[0]);
});

function buildSourcePayload(extraParams = {}) {
  if (S.file) {
    const fd = new FormData();
    fd.append("file", S.file, S.file.name);
    for (const [k, v] of Object.entries(extraParams)) {
      if (v !== undefined && v !== null && v !== "") fd.append(k, String(v));
    }
    return { body: fd, isFormData: true };
  }
  if (S.sampleId) {
    return { body: { sample_id: S.sampleId, ...extraParams }, isFormData: false };
  }
  throw new Error("Upload an image file or select a sample photograph first.");
}

// ------------------------------------------------------------------ samples
async function loadSamples() {
  try {
    const res = await apiGet("/api/images/samples");
    S.samples = res.data.samples || [];
    if (!S.samples.length) {
      clear(el.samplesBox).append(h("p", { class: "small muted", text: "No sample photographs are installed." }));
      return;
    }
    clear(el.samplesBox).append(...S.samples.map((s) => h("button", {
      type: "button", class: "sample-card", "data-sample-id": s.id, "aria-pressed": "false", title: s.description,
      onclick: () => selectSample(s),
    },
    h("img", { src: s.url, alt: `${s.label} sample` }),
    h("div", { class: "sample-meta" }, h("strong", { text: s.label }), h("span", { class: "faint", text: `${s.category} · ${s.mode}` })))));
    const initial = S.samples.find((s) => s.id === "architecture") || S.samples[0];
    if (initial) selectSample(initial, false);
  } catch (err) {
    clear(el.samplesBox).append(h("p", { class: "small muted", text: `Could not load sample images: ${err.message}` }));
  }
}

function selectSample(s, notify = true) {
  S.file = null;
  S.sampleId = s.id;
  el.fileInput.value = "";
  highlightSampleCard(s.id);
  showSourcePreview({ url: s.url, isBlob: false, name: `${s.label} (sample)`, w: s.width, h: s.height, bytes: s.file_bytes, modeText: s.mode });
  if (notify) toast(`Selected sample "${s.label}".`, "info");
}

// ------------------------------------------------------------------ TAB 1: SVD & PCA Studio
$$('input[name="method"]', el.form).forEach((r) => r.addEventListener("change", syncMethodUI));
el.rankRange.addEventListener("input", () => setRank(el.rankRange.value));
el.rankNum.addEventListener("input", () => {
  const v = Number(el.rankNum.value);
  if (Number.isFinite(v) && v >= 1) setRank(v);
});
$$("#ic-presets .kbtn").forEach((b) => b.addEventListener("click", () => setRank(presetValues(maxRankForCurrent())[b.dataset.preset])));

function setBusy(on, text = "Processing image on server…") {
  S.running = on;
  el.processBtn.disabled = on;
  el.resetBtn.disabled = on;
  clear(el.processBtn).append(...(on ? [h("span", { class: "spinner" }), "Processing…"] : [icon("play"), "Process Image"]));
  el.progress.hidden = !on;
  el.progressText.textContent = text;
}

el.resetBtn.addEventListener("click", () => {
  revokePreview();
  S.file = null;
  S.sampleId = null;
  S.result = null;
  S.lastJob = null;
  S.origW = S.origH = S.procW = S.procH = S.origBytes = 0;
  el.fileInput.value = "";
  el.previewCard.hidden = true;
  el.resizeNotice.hidden = true;
  el.fileErr.hidden = true;
  el.output.hidden = true;
  el.emptySlot.hidden = false;
  el.advisorRes.hidden = true;
  clear(el.errorSlot);
  highlightSampleCard(null);
  const svdRadio = $('input[name="method"][value="svd"]', el.form);
  if (svdRadio) svdRadio.checked = true;
  setRankMode("manual");
  el.aspectPad.checked = false;
  el.invert.checked = false;
  syncMethodUI();
  setRank(50);
  toast("Studio reset.", "info");
});

el.form.addEventListener("submit", async (e) => {
  e.preventDefault();
  if (S.running) return;
  clear(el.errorSlot);
  const isAuto = S.method === "svd" && S.rankMode !== "manual";
  const k = Number(el.rankNum.value);
  const mx = maxRankForCurrent();
  if (!isAuto && (!Number.isInteger(k) || k < 1 || k > mx)) {
    const err = new Error(`Enter a whole rank between 1 and ${mx}.`);
    clear(el.errorSlot).append(errorNotice(err));
    return;
  }
  const params = {
    method: S.method,
    mode: S.method === "svd" ? S.rankMode : "manual",
    target_energy: isAuto ? Number(el.energySel.value) : undefined,
    rank: isAuto ? 1 : k,
    aspect_pad: el.aspectPad.checked,
    invert: el.invert.checked,
  };
  let req;
  try { req = buildSourcePayload(params); } catch (err) { clear(el.errorSlot).append(errorNotice(err)); return; }
  setBusy(true, S.method === "svd"
    ? (isAuto ? `Computing SVD and recommending smallest rank for ${params.target_energy}% energy…` : `Computing exact truncated SVD (rank ${k})…`)
    : `Running Fashion-MNIST PCA reconstruction (k=${k})…`);
  try {
    const res = await apiPost("/api/images/compress", req.body);
    S.result = res.data;
    S.lastJob = { ...params, rank: res.data.rank.selected, sampleId: S.sampleId, file: S.file };
    renderSingleResult(res.data, res.metadata, res.warnings || []);
    addHistory({
      algorithm: "image_compression",
      label: `${res.data.method === "svd" ? "Truncated SVD" : "Fashion PCA"} k=${res.data.rank.selected}`,
      input_dims: `${res.data.dimensions.processed.width}×${res.data.dimensions.processed.height} ${res.data.dimensions.processed.mode}`,
      output_dims: `${res.data.dimensions.reconstructed.width}×${res.data.dimensions.reconstructed.height} (k=${res.data.rank.selected})`,
      params: { method: res.data.method, mode: res.data.params.mode, target_energy: res.data.params.target_energy, rank: res.data.rank.selected },
      metrics: { energy_pct: Number((res.data.metrics.retained_energy * 100).toFixed(2)), mse: res.data.metrics.mse, psnr_db: res.data.metrics.psnr_db, ssim: Number(res.data.metrics.ssim.toFixed(4)) },
      duration_s: res.data.timing?.total_seconds,
    });
    historyCtrl.refresh();
    (res.warnings || []).forEach((w) => toast(w, "warn"));
    toast(`Done in ${fmt.sec(res.data.timing?.total_seconds)}.`, "success");
  } catch (err) {
    clear(el.errorSlot).append(errorNotice(err, { onRetry: err.code === "busy" || err.code === "rate_limited" ? () => el.form.requestSubmit() : null }));
    toast(err.message, "error");
  } finally {
    setBusy(false);
  }
});

function renderSingleResult(r, meta, warnings) {
  el.emptySlot.hidden = true;
  el.output.hidden = false;

  const isFashion = r.method === "fashion_pca";
  const dOrig = r.dimensions.original_upload;
  const dProc = r.dimensions.processed;
  const dRec = r.dimensions.reconstructed;
  const m = r.metrics;
  const mc = r.metrics_display_clipped;
  const st = r.storage;
  const rk = r.rank;

  if (r.images.original_display && (!el.sourcePreview.getAttribute("src") || S.origW === 0)) {
    el.sourcePreview.src = r.images.original_display;
    el.sourcePreview.hidden = false;
  }
  if (!isFashion) {
    S.origW = dOrig.width; S.origH = dOrig.height; S.procW = dProc.width; S.procH = dProc.height; S.isGray = dProc.channels === 1;
    el.sourceDims.textContent = `${fmt.int(dOrig.width)} × ${fmt.int(dOrig.height)} px · ${dOrig.format} (${dOrig.mode})`;
    updateResizeNotice();
    if (S.rankMode === "manual") setRank(rk.selected);
  }

  // Advisor result summary box
  if (!isFashion && r.recommendation) {
    const rec = r.recommendation;
    clear(el.advisorRes).append(
      h("div", {}, h("strong", { text: `Recommended k = ${rec.recommended_rank}` }), ` (selected k = ${rec.selected_rank}, ${(rec.retained_energy * 100).toFixed(2)}% energy)`),
      h("div", { class: "hint", text: rec.reason, style: "margin-top:3px" }),
      h("div", { class: "hint", text: rec.aggregation_note, style: "margin-top:3px" }));
    el.advisorRes.hidden = false;
  } else {
    el.advisorRes.hidden = true;
  }

  resultBar($("#ic-resultbar"), { ...r, timing: r.timing }, { ...meta, custom_dataset: !meta.is_sample });
  clear($("#ic-warnings")).append(...warnings.map((w) => h("div", { class: "notice warn", role: "status", style: "margin-top:8px" }, icon("alert"), h("p", { text: w }))));
  renderInterpretation($("#ic-interpretation"), r.interpretation);

  $("#ic-view-title").textContent = `${r.method_label} · rank k = ${fmt.int(rk.selected)}`;
  $("#ic-equation").textContent = r.equation;

  const sideGrid = $("#ic-side-grid");
  sideGrid.classList.toggle("has-four", isFashion);
  $("#ic-img-orig").src = r.images.original_display;
  $("#ic-img-recon").src = r.images.reconstruction;
  $("#ic-img-heat").src = r.images.error_heatmap;
  $("#ic-img-recon").classList.toggle("pixelated", isFashion);
  $("#ic-img-heat").classList.toggle("pixelated", isFashion);
  $("#ic-fig-model-input").hidden = !isFashion;
  if (isFashion) $("#ic-img-model-input").src = r.images.model_input;

  $("#ic-cap-orig").textContent = isFashion ? `${fmt.int(dOrig.width)} × ${fmt.int(dOrig.height)} px (${dOrig.format})` : `${fmt.int(dProc.width)} × ${fmt.int(dProc.height)} px (${dProc.mode})`;
  $("#ic-cap-recon-title").textContent = `Reconstructed (k=${rk.selected})`;
  $("#ic-cap-recon").textContent = `${fmt.int(dRec.width)} × ${fmt.int(dRec.height)} px · PSNR ${m.psnr_label}`;
  $("#ic-cap-heat").textContent = `max ${m.error_display_max.toFixed(3)}`;
  $("#ic-heat-max").textContent = m.error_display_max.toFixed(3);
  $("#ic-heat-stats").textContent = `mean ${m.error_mean.toFixed(4)} · p95 ${m.error_p95.toFixed(4)} (${r.images.error_scale_note})`;

  const baBefore = $("#ic-ba-before"), baAfter = $("#ic-ba-after");
  baBefore.src = isFashion ? r.images.model_input : r.images.original_display;
  baAfter.src = r.images.reconstruction;
  baBefore.classList.toggle("pixelated", isFashion);
  baAfter.classList.toggle("pixelated", isFashion);
  $("#ic-ba-label-l").textContent = isFashion ? "Model input (28×28)" : "Original";
  $("#ic-ba-label-r").textContent = `Reconstructed (k=${rk.selected})`;
  setSliderSplit(Number(el.baRange.value) || 50);

  el.zoomOrig.src = isFashion ? r.images.model_input : r.images.original_display;
  el.zoomRecon.src = r.images.reconstruction;
  $("#ic-zoom-orig-label").textContent = isFashion ? "Model input (28×28)" : "Original";
  $("#ic-zoom-recon-label").textContent = `Reconstructed (k=${rk.selected})`;
  applyZoom();

  const rankNote = rk.original_matrix_rank !== null ? `of max ${fmt.int(rk.max_possible)} (matrix rank ${fmt.int(rk.original_matrix_rank)})` : `of ${fmt.int(rk.max_possible)} fitted PCs (784 features)`;
  kpiStrip($("#ic-kpis"), [
    { label: "Original upload", value: `${fmt.int(dOrig.width)}×${fmt.int(dOrig.height)}`, unit: "px", note: `${dOrig.format} · ${fmtBytes(st.original_upload_bytes)}` },
    { label: "Processed / output", value: `${fmt.int(dRec.width)}×${fmt.int(dRec.height)}`, unit: "px", note: isFashion ? "resized to 28×28 grayscale" : `preserved (${dRec.mode}, ${dRec.channels} ch)` },
    { label: "Selected rank", value: fmt.int(rk.selected), note: rankNote },
    { label: isFashion ? "Model variance" : "Retained energy", value: fmt.pct(m.retained_energy, 2), note: isFashion ? "Fashion-MNIST training set" : "Frobenius norm² ratio" },
    { label: "MSE (unclipped)", value: fmt.mse(m.mse), note: `0–1 scale · RMSE ${m.rmse.toFixed(4)}` },
    { label: "PSNR", value: m.psnr_infinite ? "∞ dB" : `${m.psnr_db.toFixed(2)}`, unit: m.psnr_infinite ? "" : "dB", note: m.psnr_infinite ? "exact match (MSE ≈ 0)" : "unclipped, 0–1 range" },
    { label: "SSIM", value: fmt.num(m.ssim, 4), note: "Gaussian 11×11, unclipped" },
    { label: "Est. scalar ratio", value: st.reduces_scalar_count ? `${st.estimated_scalar_ratio.toFixed(2)}×` : `${st.estimated_scalar_ratio.toFixed(2)}× (larger)`, note: `${st.estimated_scalar_change_pct >= 0 ? "-" : "+"}${Math.abs(st.estimated_scalar_change_pct).toFixed(1)}% scalars`, info: st.formula },
    { label: "Processing time", value: fmt.sec(r.timing.total_seconds), note: `compute ${fmt.sec(r.timing.compute_seconds)}` },
  ]);

  const qRows = [
    ["MSE (0–1 scale)", fmt.mse(m.mse), fmt.mse(mc.mse)],
    ["RMSE (0–1 scale)", m.rmse.toFixed(6), mc.rmse.toFixed(6)],
    ["MSE (0–255 scale)", m.mse_255_scale.toFixed(3), mc.mse_255_scale.toFixed(3)],
    ["RMSE (0–255 scale)", m.rmse_255_scale.toFixed(3), mc.rmse_255_scale.toFixed(3)],
    ["PSNR", m.psnr_label, mc.psnr_label],
    ["SSIM", m.ssim.toFixed(5), mc.ssim.toFixed(5)],
    ["Values clipped for display", `${fmt.int(m.pixels_clipped_for_display)} / ${fmt.int(m.total_values)}`, "applied"],
  ];
  if (rk.channel_ranks) qRows.push(["Matrix rank per channel", Object.entries(rk.channel_ranks).map(([c, v]) => `${c}=${v}`).join(", "), "—"]);
  if (m.retained_energy_per_channel) qRows.push(["Energy kept per channel", Object.entries(m.retained_energy_per_channel).map(([c, v]) => `${c}=${(v * 100).toFixed(2)}%`).join(", "), "—"]);
  clear($("#ic-quality-table")).append(table(["Metric", "Unclipped (exact)", "Display-clipped [0, 1]"], qRows, { rightFrom: 1 }));
  $("#ic-quality-note").textContent = "DimenLab reports unclipped metrics as the primary scientific measurement.";

  const badge = (ok) => h("span", { class: `badge ${ok ? "live" : "warn-badge"}`, text: ok ? "Smaller" : "Larger" });
  clear($("#ic-storage-table")).append(table(["Representation", "Size", "Ratio / formula", "vs baseline"], [
    ["Original uploaded file", fmtBytes(st.original_upload_bytes), "baseline", "—"],
    ["Processed PNG (metadata stripped)", fmtBytes(st.processed_png_bytes), "lossless PNG", "—"],
    ["Reconstructed PNG (actual file)", fmtBytes(st.reconstructed_png_bytes), st.actual_png_vs_upload_ratio ? `${st.actual_png_vs_upload_ratio.toFixed(2)}× vs upload` : "N/A", badge(st.reduces_actual_file_vs_upload)],
    ["Original pixel scalars", fmt.int(st.original_scalars), "H × W × C", "—"],
    ["Low-rank scalars (math estimate)", fmt.int(st.low_rank_scalars), `${st.estimated_scalar_ratio.toFixed(2)}×`, badge(st.reduces_scalar_count)],
    ["Raw 8-bit pixel array (uint8)", fmtBytes(st.original_uint8_bytes), "1 byte / scalar", "—"],
    ["Low-rank factors (float32)", fmtBytes(st.low_rank_float32_bytes), `${st.estimated_float32_vs_uint8_ratio.toFixed(2)}× vs uint8`, badge(st.reduces_vs_uint8_as_float32)],
    ["Low-rank factors (float16, theoretical)", fmtBytes(st.low_rank_float16_bytes), "2 bytes / scalar", badge(st.low_rank_float16_bytes < st.original_uint8_bytes)],
  ], { rightFrom: 1 }));
  $("#ic-storage-note").textContent = `${st.formula}. ${st.note}`;

  $("#ic-spectrum-panel").hidden = !r.spectrum;
  if (r.spectrum) drawSpectrum(r);
  drawStorageChart(st);
  clear($("#ic-notes")).append(...(r.notes || []).map((n) => h("li", { text: n })));

  exportBar($("#ic-exports"), () => S.result, ["config_json", "metrics_json", "metrics_csv", "report"], {
    config_json: { label: "Experiment report (JSON)" },
  });

  $("#ic-dl-png").onclick = () => {
    const uri = r.images.reconstruction_download_png || r.images.reconstruction;
    saveBlob(dataUriToBlob(uri), `dimenlab_${r.method}_k${rk.selected}_${dRec.width}x${dRec.height}.png`);
    toast(`Saved reconstructed PNG (${dRec.width}×${dRec.height} px).`, "success");
  };
  $("#ic-dl-npz").onclick = async (ev) => {
    const btn = ev.currentTarget;
    btn.disabled = true;
    try {
      const job = S.lastJob;
      if (!job) return;
      const req = job.file ? (() => {
        const fd = new FormData();
        fd.append("file", job.file, job.file.name);
        fd.append("method", job.method);
        fd.append("rank", String(job.rank));
        fd.append("aspect_pad", String(job.aspect_pad));
        fd.append("invert", String(job.invert));
        return [fd, true];
      })() : [{ sample_id: job.sampleId, method: job.method, rank: job.rank, aspect_pad: job.aspect_pad, invert: job.invert }, false];
      const name = await downloadCompressedNpz(req[0], req[1]);
      toast(`Saved ${name}`, "success");
    } catch (err) {
      toast(err.message, "error");
    } finally {
      btn.disabled = false;
    }
  };
  resizeAll(el.output);
}

function drawSpectrum(r) {
  const sp = r.spectrum;
  const mode = $$('input[name="ic-spec-mode"]').find((x) => x.checked)?.value || "energy";
  const chColor = { Gray: seriesColor(0), R: seriesColor(7), G: seriesColor(5), B: seriesColor(0) };
  const shapes = (t) => {
    const out = [{ type: "line", yref: "paper", x0: sp.selected_rank, x1: sp.selected_rank, y0: 0, y1: 1, line: { color: t.accent, width: 1.5, dash: "dash" } }];
    if (r.rank.break_even_rank && r.rank.break_even_rank <= sp.max_rank) {
      out.push({ type: "line", yref: "paper", x0: r.rank.break_even_rank, x1: r.rank.break_even_rank, y0: 0, y1: 1, line: { color: t.text3, width: 1, dash: "dot" } });
    }
    return { shapes: out };
  };
  if (mode === "energy") {
    lines($("#ic-chart-spectrum"), {
      series: Object.entries(sp.cumulative_energy_per_channel).map(([name, arr]) => ({ name: `${name} energy %`, x: sp.ranks, y: arr.map((v) => v * 100), color: chColor[name] })),
      xTitle: "Rank k", yTitle: "Retained energy (%)", yRange: [0, 102], extra: shapes, filename: "dimenlab-svd-energy",
    });
    $("#ic-chart-spectrum-caption").textContent = `Dashed accent line: k=${sp.selected_rank} (${fmt.pct(r.metrics.retained_energy, 2)} total energy). Dotted grey: break-even k=${r.rank.break_even_rank}.`;
  } else {
    lines($("#ic-chart-spectrum"), {
      series: Object.entries(sp.singular_values).map(([name, arr]) => ({ name: `${name} σᵢ`, x: sp.ranks, y: arr.map((v) => Math.max(v, 1e-6)), color: chColor[name] })),
      xTitle: "Index", yTitle: "Singular value (log)", logY: true, extra: shapes, filename: "dimenlab-svd-spectrum",
    });
    $("#ic-chart-spectrum-caption").textContent = "Steeper drop means fewer rank-1 layers capture most image structure.";
  }
}

function drawStorageChart(st) {
  const labels = ["Original upload", "Processed PNG", "Recon PNG", "Raw uint8", "Factors float32"];
  const values = [st.original_upload_bytes, st.processed_png_bytes, st.reconstructed_png_bytes, st.original_uint8_bytes, st.low_rank_float32_bytes].map((b) => Number((b / 1024).toFixed(1)));
  const colors = [seriesColor(0), seriesColor(6), st.reduces_actual_file_vs_upload ? seriesColor(2) : seriesColor(1), seriesColor(3), st.reduces_vs_uint8_as_float32 ? seriesColor(2) : seriesColor(7)];
  bar($("#ic-chart-storage"), { x: labels, y: values, colors, yTitle: "Size (KB)", hoverFmt: "%{y:.1f} KB", text: values.map((v) => `${v} KB`), filename: "dimenlab-storage-comparison" });
  $("#ic-chart-storage-caption").textContent = "Teal means smaller than its baseline (Recon PNG vs upload; float32 factors vs raw uint8).";
}

$$('input[name="ic-spec-mode"]').forEach((r) => r.addEventListener("change", () => { if (S.result) drawSpectrum(S.result); }));

function bindSlider(stage, clip, divider, range, out) {
  function setSplit(pct) {
    const c = Math.max(0, Math.min(100, pct));
    clip.style.clipPath = `inset(0 ${100 - c}% 0 0)`;
    divider.style.left = `${c}%`;
    range.value = String(Math.round(c));
    out.textContent = `${Math.round(c)}%`;
  }
  range.addEventListener("input", () => setSplit(Number(range.value)));
  let dragging = false;
  const move = (x) => {
    const rect = stage.getBoundingClientRect();
    if (rect.width) setSplit(((x - rect.left) / rect.width) * 100);
  };
  stage.addEventListener("pointerdown", (e) => { dragging = true; stage.setPointerCapture?.(e.pointerId); move(e.clientX); });
  stage.addEventListener("pointermove", (e) => { if (dragging) move(e.clientX); });
  stage.addEventListener("pointerup", () => { dragging = false; });
  stage.addEventListener("pointercancel", () => { dragging = false; });
  return setSplit;
}
const setSliderSplit = bindSlider(el.baStage, el.baClip, el.baDivider, el.baRange, el.baOut);
const setGalSplit = bindSlider($("#gal-ba-inner"), $("#gal-ba-clip"), $("#gal-ba-divider"), $("#gal-ba-range"), $("#gal-ba-out"));

function applyZoom() {
  const z = Number($$('input[name="ic-zoom"]').find((x) => x.checked)?.value || 1);
  const pix = el.zoomPix.checked;
  for (const img of [el.zoomOrig, el.zoomRecon]) {
    img.style.width = `${z * 100}%`;
    img.classList.toggle("pixelated", pix);
  }
}
$$('input[name="ic-zoom"]').forEach((r) => r.addEventListener("change", applyZoom));
el.zoomPix.addEventListener("change", applyZoom);
let syncingScroll = false;
[ [el.zoomLeft, el.zoomRight], [el.zoomRight, el.zoomLeft] ].forEach(([a, b]) => {
  a.addEventListener("scroll", () => {
    if (syncingScroll) return;
    syncingScroll = true; b.scrollLeft = a.scrollLeft; b.scrollTop = a.scrollTop; syncingScroll = false;
  });
});

// ------------------------------------------------------------------ TAB 2: Multi-Rank Gallery
$("#gal-run-btn").addEventListener("click", async () => {
  clear($("#gal-error"));
  let req;
  try { req = buildSourcePayload({}); } catch (err) { clear($("#gal-error")).append(errorNotice(err)); return; }
  const btn = $("#gal-run-btn");
  btn.disabled = true;
  $("#gal-progress").hidden = false;
  try {
    const res = await apiPost("/api/images/compare-ranks", req.body);
    S.gallery = res.data;
    renderGallery(res.data, res.warnings || []);
    addHistory({
      algorithm: "multi_rank_svd",
      label: `Rank Gallery (${res.data.items.length} ranks)`,
      input_dims: `${res.data.dimensions.processed.width}×${res.data.dimensions.processed.height} ${res.data.dimensions.processed.mode}`,
      output_dims: `k=${res.data.rank_summary.ranks_evaluated.join(",")}`,
      params: { ranks: res.data.rank_summary.ranks_evaluated.length, dtype: res.data.rank_summary.svd_compute_dtype },
      metrics: { low_mse: res.data.items[0].mse, high_mse: res.data.items[res.data.items.length - 1].mse },
      duration_s: res.data.timing?.total_seconds,
    });
    historyCtrl.refresh();
    toast(`Generated ${res.data.items.length} rank previews from a single SVD.`, "success");
  } catch (err) {
    clear($("#gal-error")).append(errorNotice(err));
    toast(err.message, "error");
  } finally {
    btn.disabled = false;
    $("#gal-progress").hidden = true;
  }
});

function renderGallery(d, warnings) {
  $("#gal-output").hidden = false;
  clear($("#gal-warnings")).append(...warnings.map((w) => h("div", { class: "notice warn" }, icon("alert"), h("p", { text: w }))));
  renderInterpretation($("#gal-interpretation"), d.interpretation);
  $("#gal-timing").textContent = `SVD once: ${fmt.sec(d.timing.svd_once_seconds)} · all ${d.items.length} ranks: ${fmt.sec(d.timing.total_seconds)} (${d.rank_summary.svd_compute_dtype})`;

  clear($("#gal-cards")).append(...d.items.map((it) => h("article", { class: `rank-card${it.is_full_rank ? " is-full" : ""}` },
    h("img", { src: it.preview, alt: `SVD rank ${it.rank} reconstruction` }),
    h("div", { class: "rank-card-body" },
      h("strong", {}, `k = ${it.rank}${it.is_full_rank ? " (full)" : ""}`, h("span", { class: `badge ${it.reduces_scalar_count ? "live" : "warn-badge"}`, text: it.reduces_scalar_count ? `${it.scalar_ratio.toFixed(1)}×` : "larger" })),
      h("div", { class: "rank-card-stats" },
        h("span", { text: `MSE ${fmt.mse(it.mse)}` }),
        h("span", { text: `RMSE ${it.rmse.toFixed(3)}` }),
        h("span", { text: `PSNR ${it.psnr_infinite ? "∞" : it.psnr_db.toFixed(1) + "dB"}` }),
        h("span", { text: `SSIM ${it.ssim.toFixed(3)}` }),
        h("span", { text: `E ${it.retained_energy_pct.toFixed(1)}%` }),
        h("span", { text: `${fmtBytes(it.low_rank_float32_bytes)}` })),
      h("div", { class: "btn-row", style: "margin-top:4px;gap:4px" },
        h("button", {
          type: "button", class: "btn btn-sm",
          onclick: () => {
            const svdRadio = $('input[name="method"][value="svd"]', el.form);
            if (svdRadio) svdRadio.checked = true;
            setRankMode("manual");
            syncMethodUI();
            setRank(it.rank);
            $("#tab-mode-single").click();
            toast(`Loaded rank k=${it.rank} into Studio controls.`, "info");
          },
        }, "Studio"),
        h("button", {
          type: "button", class: "btn btn-sm",
          onclick: () => {
            downloadDataUri(it.preview, buildFilename("SVD", `Rank${it.rank}`, `${d.dimensions.processed.width}x${d.dimensions.processed.height}`, "png"));
            toast(`Saved rank k=${it.rank} PNG.`, "success");
          },
        }, icon("download"), "PNG"))))));

  const galZipBtn = $("#gal-zip-btn");
  if (galZipBtn) {
    galZipBtn.hidden = false;
    galZipBtn.onclick = async () => {
      galZipBtn.disabled = true;
      try {
        const dims = `${d.dimensions.processed.width}x${d.dimensions.processed.height}`;
        const entries = d.items.map((it) => ({
          filename: buildFilename("SVD", `Rank${it.rank}`, dims, "png"),
          dataUri: it.preview,
        }));
        entries.push({
          filename: buildFilename("SVD_Gallery", "Metrics", dims, "json"),
          text: JSON.stringify({ dimensions: d.dimensions, rank_summary: d.rank_summary, charts: d.charts }, null, 2),
        });
        const saved = await downloadClientZip(entries, buildFilename("SVD_Gallery", `${d.items.length}Ranks`, dims, "zip"));
        toast(`Saved ${saved} (${entries.length} files)`, "success");
      } catch (err) {
        toast(err?.message || "Gallery ZIP failed.", "error");
      } finally {
        galZipBtn.disabled = false;
      }
    };
  }

  // Sync slider selectors
  const lSel = $("#gal-left-sel"), rSel = $("#gal-right-sel");
  const opts = d.items.map((it) => ({ value: String(it.rank), text: `k=${it.rank}` }));
  clear(lSel).append(...opts.map((o) => h("option", { value: o.value, text: o.text })));
  clear(rSel).append(...opts.map((o) => h("option", { value: o.value, text: o.text })));
  lSel.value = opts[0].value;
  rSel.value = opts[opts.length - 1].value;
  const syncGalSlider = () => {
    const L = d.items.find((x) => String(x.rank) === lSel.value) || d.items[0];
    const R = d.items.find((x) => String(x.rank) === rSel.value) || d.items[d.items.length - 1];
    $("#gal-ba-before").src = L.preview;
    $("#gal-ba-after").src = R.preview;
    $("#gal-ba-label-l").textContent = `k=${L.rank} (${L.retained_energy_pct.toFixed(1)}%)`;
    $("#gal-ba-label-r").textContent = `k=${R.rank} (${R.retained_energy_pct.toFixed(1)}%)`;
    setGalSplit(Number($("#gal-ba-range").value) || 50);
  };
  lSel.onchange = syncGalSlider;
  rSel.onchange = syncGalSlider;
  syncGalSlider();

  $$('input[name="gal-zoom"]').forEach((r) => {
    r.onchange = () => {
      const z = Number($$('input[name="gal-zoom"]').find((x) => x.checked)?.value || 1);
      $("#gal-ba-inner").style.width = `${z * 100}%`;
    };
  });

  // 5 interactive Plotly charts
  const c = d.charts;
  lines($("#gal-chart-mse"), { series: [{ name: "MSE (0–1)", x: c.ranks, y: c.mse, color: seriesColor(7) }], xTitle: "Rank k", yTitle: "MSE (unclipped)", filename: "dimenlab-gallery-mse" });
  const finPts = c.ranks.map((rk, i) => ({ x: rk, y: c.psnr_db[i] })).filter((p) => p.y !== null && Number.isFinite(p.y));
  lines($("#gal-chart-psnr"), { series: [{ name: "PSNR (dB)", x: finPts.map((p) => p.x), y: finPts.map((p) => p.y), color: seriesColor(2) }], xTitle: "Rank k", yTitle: "PSNR (dB)", filename: "dimenlab-gallery-psnr" });
  lines($("#gal-chart-ssim"), { series: [{ name: "SSIM", x: c.ranks, y: c.ssim, color: seriesColor(0) }], xTitle: "Rank k", yTitle: "SSIM", yRange: [0, 1.03], filename: "dimenlab-gallery-ssim" });
  lines($("#gal-chart-energy"), { series: [{ name: "Retained energy %", x: c.ranks, y: c.retained_energy_pct, color: seriesColor(5) }], xTitle: "Rank k", yTitle: "Energy (%)", yRange: [0, 102], filename: "dimenlab-gallery-energy" });
  lines($("#gal-chart-size"), {
    series: [
      { name: "Low-rank scalars k(H+W+1)C", x: c.ranks, y: c.estimated_scalars, color: seriesColor(0) },
      { name: "Original pixel scalars H×W×C", x: c.ranks, y: c.original_scalars, color: seriesColor(1), dash: "dash" },
    ],
    xTitle: "Rank k", yTitle: "Scalar count", filename: "dimenlab-gallery-size",
  });
  resizeAll($("#gal-output"));
}

// ------------------------------------------------------------------ TAB 3: PCA vs SVD (28x28)
$("#cmp-kpca").addEventListener("input", (e) => { $("#cmp-kpca-out").textContent = e.target.value; });
$("#cmp-rsvd").addEventListener("input", (e) => { $("#cmp-rsvd-out").textContent = e.target.value; });
$("#cmp-run-btn").addEventListener("click", async () => {
  clear($("#cmp-error"));
  const k_pca = Number($("#cmp-kpca").value);
  const r_svd = Number($("#cmp-rsvd").value);
  let req;
  try { req = buildSourcePayload({ k_pca, r_svd, aspect_pad: $("#cmp-pad").checked, invert: $("#cmp-invert").checked }); }
  catch (err) { clear($("#cmp-error")).append(errorNotice(err)); return; }
  $("#cmp-run-btn").disabled = true;
  $("#cmp-progress").hidden = false;
  try {
    const res = await apiPost("/api/images/compare-pca-svd", req.body);
    renderPcaVsSvd(res.data, res.warnings || []);
    addHistory({
      algorithm: "pca_vs_svd",
      label: `PCA k=${k_pca} vs SVD r=${r_svd}`,
      input_dims: "28×28 L (784 px)",
      output_dims: `PCA:${k_pca} vs SVD:${r_svd}×57`,
      params: { k_pca, r_svd },
      metrics: { pca_mse: res.data.pca.metrics.mse, svd_mse: res.data.svd.metrics.mse },
      duration_s: res.data.timing?.total_seconds,
    });
    historyCtrl.refresh();
    toast("PCA vs SVD comparison complete.", "success");
  } catch (err) {
    clear($("#cmp-error")).append(errorNotice(err));
    toast(err.message, "error");
  } finally {
    $("#cmp-run-btn").disabled = false;
    $("#cmp-progress").hidden = true;
  }
});

function renderPcaVsSvd(d, warnings) {
  $("#cmp-output").hidden = false;
  clear($("#cmp-warnings")).append(...warnings.map((w) => h("div", { class: "notice warn" }, icon("alert"), h("p", { text: w }))));
  renderInterpretation($("#cmp-interpretation"), d.interpretation);
  $("#cmp-scale-note").textContent = d.images.error_scale_note;
  $("#cmp-img-in").src = d.images.shared_input;
  $("#cmp-img-pca").src = d.images.pca_reconstruction;
  $("#cmp-img-svd").src = d.images.svd_reconstruction;
  $("#cmp-img-pca-err").src = d.images.pca_error_heatmap;
  $("#cmp-img-svd-err").src = d.images.svd_error_heatmap;
  $("#cmp-cap-pca").textContent = `k=${d.pca.k} · MSE ${d.pca.metrics.mse.toFixed(5)}`;
  $("#cmp-cap-svd").textContent = `r=${d.svd.rank} · MSE ${d.svd.metrics.mse.toFixed(5)}`;
  $("#cmp-cap-pca-err").textContent = `PSNR ${d.pca.metrics.psnr_label}`;
  $("#cmp-cap-svd-err").textContent = `PSNR ${d.svd.metrics.psnr_label}`;

  clear($("#cmp-summary-table")).append(table(["Property", "Fashion-MNIST PCA", "Per-Image SVD"], [
    ["Parameter selected", `k = ${d.pca.k} components`, `r = ${d.svd.rank} rank`],
    ["Per-image scalars", `${fmt.int(d.pca.latent_scalars)} latent floats`, `${fmt.int(d.svd.factor_scalars)} factor floats (r×57)`],
    ["Per-image float32 bytes", fmtBytes(d.pca.latent_float32_bytes), fmtBytes(d.svd.factor_float32_bytes)],
    ["Shared model storage overhead", `${fmtBytes(d.pca.shared_model_full_float32_bytes)} (${fmt.int(d.pca.shared_model_full_scalars)} floats)`, "0 B (no model)"],
    ["Variance / energy metric", `${(d.pca.training_variance_retained * 100).toFixed(2)}% (training set)`, `${(d.svd.retained_energy * 100).toFixed(2)}% (this image)`],
    ["Unclipped MSE (0–1)", d.pca.metrics.mse.toFixed(6), d.svd.metrics.mse.toFixed(6)],
    ["PSNR", d.pca.metrics.psnr_label, d.svd.metrics.psnr_label],
    ["SSIM", d.pca.metrics.ssim.toFixed(4), d.svd.metrics.ssim.toFixed(4)],
  ], { rightFrom: 1 }));

  clear($("#cmp-budget-table")).append(table(["SVD rank (scalars)", "SVD MSE", "SVD SSIM", "Matched PCA k", "PCA MSE", "PCA SSIM", "Exact match?"], d.matched_budget.map((row) => [
    `r=${row.svd_rank} (${row.svd_scalars})`, row.svd_mse.toFixed(5), row.svd_ssim.toFixed(4),
    `k=${row.pca_k}`, row.pca_mse.toFixed(5), row.pca_ssim.toFixed(4),
    row.budget_exact_match ? "Yes" : "Capped at 200",
  ]), { rightFrom: 1 }));
}

// ------------------------------------------------------------------ TAB 4: Target File Size
$$("#tgt-presets .kbtn").forEach((b) => {
  b.addEventListener("click", () => {
    $("#tgt-kb").value = b.dataset.kb;
    $$("#tgt-presets .kbtn").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
  });
});
$("#tgt-run-btn").addEventListener("click", async () => {
  clear($("#tgt-error"));
  const kb = Number($("#tgt-kb").value);
  if (!Number.isFinite(kb) || kb < 5 || kb > 10240) {
    clear($("#tgt-error")).append(errorNotice(new Error("Enter a target size between 5 KB and 10,240 KB (10 MB).")));
    return;
  }
  const params = { target_bytes: Math.round(kb * 1024), output_format: $("#tgt-fmt").value, allow_resize: $("#tgt-allow-resize").checked };
  let req;
  try { req = buildSourcePayload(params); } catch (err) { clear($("#tgt-error")).append(errorNotice(err)); return; }
  $("#tgt-run-btn").disabled = true;
  $("#tgt-progress").hidden = false;
  try {
    const res = await apiPost("/api/images/target-size", req.body);
    S.targetResult = res.data;
    renderTargetSize(res.data, res.warnings || []);
    addHistory({
      algorithm: "target_file_size",
      label: `Target ${Math.round(res.data.target_bytes / 1024)} KB (${res.data.output_format.toUpperCase()})`,
      input_dims: `${res.data.original_dimensions.width}×${res.data.original_dimensions.height}`,
      output_dims: `${res.data.output_dimensions.width}×${res.data.output_dimensions.height}`,
      params: { target_bytes: res.data.target_bytes, output_format: res.data.output_format, allow_resize: res.data.allow_resize, quality: res.data.quality_used },
      metrics: { output_bytes: res.data.output_bytes, reduction_pct: res.data.reduction_pct, achieved: res.data.target_achieved },
      duration_s: res.data.timing?.total_seconds,
    });
    historyCtrl.refresh();
    toast(res.data.target_achieved ? `Reached ${fmtBytes(res.data.output_bytes)}.` : "Target could not be met under constraints.", res.data.target_achieved ? "success" : "warn");
  } catch (err) {
    clear($("#tgt-error")).append(errorNotice(err));
    toast(err.message, "error");
  } finally {
    $("#tgt-run-btn").disabled = false;
    $("#tgt-progress").hidden = true;
  }
});

function renderTargetSize(d, warnings) {
  $("#tgt-output").hidden = false;
  clear($("#tgt-warnings")).append(...warnings.map((w) => h("div", { class: "notice warn" }, icon("alert"), h("p", { text: w }))));
  renderInterpretation($("#tgt-interpretation"), d.interpretation);
  kpiStrip($("#tgt-kpis"), [
    { label: "Status", value: d.target_achieved ? "Achieved" : "Not met", note: `${d.search_attempts} encode checks` },
    { label: "Original size", value: fmtBytes(d.original_bytes) },
    { label: "Target size", value: fmtBytes(d.target_bytes) },
    { label: "Actual output", value: fmtBytes(d.output_bytes), note: `${d.reduction_pct >= 0 ? "-" : "+"}${Math.abs(d.reduction_pct).toFixed(1)}% vs original` },
    { label: "Quality used", value: `${d.quality_used}`, unit: "/ 95", note: d.output_format.toUpperCase() },
    { label: "Resolution", value: `${d.output_dimensions.width}×${d.output_dimensions.height}`, note: d.was_resized ? `downscaled from ${d.original_dimensions.width}×${d.original_dimensions.height}` : "preserved" },
    { label: "Time", value: fmt.sec(d.timing.total_seconds) },
  ]);
  $("#tgt-title").textContent = `${d.output_format.toUpperCase()} output · ${fmtBytes(d.output_bytes)}`;
  $("#tgt-img-preview").src = d.preview_data_uri;
  $("#tgt-cap").textContent = `${d.output_dimensions.width}×${d.output_dimensions.height} px · q=${d.quality_used} · metadata stripped`;
  clear($("#tgt-metrics-table")).append(table(["Quality metric", "Value"], [
    ["MSE (0–1)", d.metrics.mse.toFixed(6)],
    ["RMSE (0–1)", d.metrics.rmse.toFixed(6)],
    ["PSNR", d.metrics.psnr_label],
    ["SSIM", d.metrics.ssim.toFixed(4)],
  ], { rightFrom: 1 }));
  $("#tgt-metrics-note").textContent = d.metrics_note;
  $("#tgt-dl-btn").onclick = () => {
    saveBlob(dataUriToBlob(d.download_data_uri), d.filename);
    toast(`Downloaded ${d.filename}`, "success");
  };
  exportBar($("#tgt-exports"), () => S.targetResult, ["config_json", "metrics_json", "metrics_csv", "report"]);
}

// ------------------------------------------------------------------ TAB 5: Image Utilities
$("#util-quality").addEventListener("input", (e) => { $("#util-q-out").textContent = e.target.value; });
$("#util-resize-mode").addEventListener("change", (e) => {
  const m = e.target.value;
  $("#util-dim-fields").hidden = m !== "dimensions";
  $("#util-aspect-wrap").hidden = m !== "dimensions";
  $("#util-pct-field").hidden = m !== "percent";
});
$("#util-run-btn").addEventListener("click", async () => {
  clear($("#util-error"));
  const params = {
    output_format: $("#util-fmt").value,
    quality: Number($("#util-quality").value),
    grayscale: $("#util-gray").checked,
    resize_mode: $("#util-resize-mode").value,
    maintain_aspect: $("#util-aspect").checked,
  };
  if (params.resize_mode === "dimensions") {
    if ($("#util-w").value) params.width = Number($("#util-w").value);
    if ($("#util-h").value) params.height = Number($("#util-h").value);
  } else if (params.resize_mode === "percent") {
    params.percent = Number($("#util-pct").value);
  }
  let req;
  try { req = buildSourcePayload(params); } catch (err) { clear($("#util-error")).append(errorNotice(err)); return; }
  $("#util-run-btn").disabled = true;
  $("#util-progress").hidden = false;
  try {
    const res = await apiPost("/api/images/utility", req.body);
    S.utilResult = res.data;
    renderUtility(res.data, res.warnings || []);
    toast(`Converted to ${res.data.output_format} (${fmtBytes(res.data.output_bytes)}).`, "success");
  } catch (err) {
    clear($("#util-error")).append(errorNotice(err));
    toast(err.message, "error");
  } finally {
    $("#util-run-btn").disabled = false;
    $("#util-progress").hidden = true;
  }
});

function renderUtility(d, warnings) {
  $("#util-output").hidden = false;
  clear($("#util-warnings")).append(...warnings.map((w) => h("div", { class: "notice warn" }, icon("alert"), h("p", { text: w }))));
  $("#util-title").textContent = `${d.output_format} output · ${d.output_dimensions.width}×${d.output_dimensions.height} px`;
  $("#util-img-preview").src = d.preview_data_uri;
  $("#util-cap").textContent = `${d.output_format} (${d.output_mode}) · ${fmtBytes(d.output_bytes)} · metadata stripped`;
  clear($("#util-table")).append(table(["Property", "Before", "After"], [
    ["Format", d.original_format, d.output_format],
    ["Color mode", d.original_mode, d.output_mode],
    ["Dimensions", `${d.original_dimensions.width}×${d.original_dimensions.height}`, `${d.output_dimensions.width}×${d.output_dimensions.height}`],
    ["File size", fmtBytes(d.original_bytes), `${fmtBytes(d.output_bytes)} (${d.reduction_pct >= 0 ? "-" : "+"}${Math.abs(d.reduction_pct).toFixed(1)}%)`],
    ["EXIF oriented", "—", d.exif_oriented ? "Yes (rotated upright)" : "Not needed"],
    ["Metadata", "Possible EXIF/ICC", "Stripped"],
  ], { rightFrom: 1 }));
  clear($("#util-notes")).append(...(d.notes || []).map((n) => h("li", { text: n })));
  $("#util-dl-btn").onclick = () => {
    saveBlob(dataUriToBlob(d.download_data_uri), d.filename);
    toast(`Downloaded ${d.filename}`, "success");
  };
}

// Init
syncMethodUI();
loadSamples();
const studioRoot = $("#ic-studio-root");
if (studioRoot?.dataset?.initialTab === "util") {
  studioTabs.select("pane-mode-util");
}
