/* Live Image Compression Studio controller.
   Supports user uploads (JPG, JPEG, PNG, WebP) and built-in original sample images.
   Never runs expensive SVD on slider moves — processing happens only when clicking Process Image. */

import { $, $$, clear, config, errorNotice, exportBar, fmt, h, icon, initTabs, kpiStrip, resultBar, table, toast } from "./app.js";
import { apiGet, apiPost, dataUriToBlob, downloadCompressedNpz, saveBlob } from "./api.js";
import { bar, lines, resizeAll, seriesColor } from "./charts.js";

const MAX_BYTES = config.max_image_upload_bytes ?? 4 * 1024 * 1024;
const MAX_DIM = config.max_image_dimension ?? 512;
const MAX_SVD_CAP = config.max_svd_rank ?? 512;
const ALLOWED_EXT = /\.(jpe?g|jpe|jfif|pjpeg|pjp|mpo|png|apng|webp|avifs?|gif|bmp|dib|tiff?|ico|cur|p[pgbn]m|pfm|tga|icb|vda|vst|pcx|dcx|qoi|jp2|j2[ck]|jpc|jpf|jpx|dds|sgi|bw|rgba?|ras|xbm|xpm|icns|psd|hei[cf]|hif)$/i;
const SVG_EXT = /\.svgz?$/i;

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
  isGray: false,
  method: "svd",
  result: null,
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
  fashionOpts: $("#ic-fashion-opts"),
  aspectPad: $("#ic-aspect-pad"),
  invert: $("#ic-invert"),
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
$("#ic-upload-limits").textContent = `JPG, PNG, WebP, AVIF, GIF, BMP, TIFF, ICO, etc. · max ${fmtMaxMb(MAX_BYTES)} MB · up to ${fmt.int(MAX_DIM)} px`;

function fmtBytes(b) {
  if (b === null || b === undefined || !Number.isFinite(Number(b))) return "N/A";
  const n = Number(b);
  if (n < 1024) return `${fmt.int(n)} B`;
  if (n < 1048576) return `${(n / 1024).toFixed(1)} KB`;
  return `${(n / 1048576).toFixed(2)} MB`;
}

function revokePreview() {
  if (S.sourceIsBlob && S.sourceUrl) {
    URL.revokeObjectURL(S.sourceUrl);
  }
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
    const chNote = S.origW > 0 ? (S.isGray === true ? "gray" : S.isGray === false ? "RGB" : "per channel") : "per channel";
    if (lrS < origS) {
      el.rankEst.textContent = `est. ${ratio.toFixed(2)}× fewer scalars (${chNote})`;
    } else {
      el.rankEst.textContent = `larger than original (${((lrS / origS - 1) * 100).toFixed(0)}% more scalars)`;
    }
    el.rankHint.textContent = `Max rank for ${S.procW}×${S.procH} px is ${mx}. Processing runs only when you click Process Image.`;
  } else {
    el.rankEst.textContent = `max ${mx}`;
    el.rankHint.textContent = "Adjust freely — processing starts only when you click Process Image.";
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
  if (!S.origW || !S.origH) {
    el.resizeNotice.hidden = true;
    return;
  }
  if (S.method === "fashion_pca") {
    clear(el.resizeNotice).append(
      h("p", {}, h("strong", { text: "Will be resized for Fashion-MNIST PCA: " }),
        `your ${fmt.int(S.origW)} × ${fmt.int(S.origH)} px image will be converted to grayscale and resized to 28 × 28 px (784 features) before projection.`)
    );
    el.resizeNotice.hidden = false;
    return;
  }
  if (Math.max(S.origW, S.origH) > MAX_DIM) {
    clear(el.resizeNotice).append(
      h("p", {}, h("strong", { text: "Image exceeds safe processing limit: " }),
        `your image is ${fmt.int(S.origW)} × ${fmt.int(S.origH)} px. On the '${config.profile || "render"}' profile (max ${fmt.int(MAX_DIM)} px longest side), it will be proportionally resized to ${fmt.int(S.procW)} × ${fmt.int(S.procH)} px before SVD compression.`)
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
  el.rankLabel.textContent = isFashion ? "Principal components (k)" : "Compression rank (k)";
  setRank(Math.min(Number(el.rankRange.value) || 50, maxRankForCurrent()));
  updateResizeNotice();
}

function highlightSampleCard(id) {
  $$(".sample-card", el.samplesBox).forEach((card) => {
    card.setAttribute("aria-pressed", String(card.dataset.sampleId === id));
  });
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

// ------------------------------------------------------------------ file intake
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
    showSourcePreview({
      url: objUrl, isBlob: true, name: file.name,
      w: probe.naturalWidth, h: probe.naturalHeight, bytes: file.size, modeText: "",
    });
    S.isGray = null;
    toast(`Loaded ${file.name} (${fmt.int(probe.naturalWidth)}×${fmt.int(probe.naturalHeight)} px). Click Process Image when ready.`, "info");
  };
  probe.onerror = () => {
    // Formats like TIFF, TGA, PPM, PCX, JPEG 2000, QOI, PSD, ICNS or misnamed images cannot always be
    // previewed natively in <img>; hand them to the server for safe decoding and format validation.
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
    setRank(Math.min(Number(el.rankRange.value) || 50, maxRankForCurrent()));
    toast(`Selected ${file.name}. The browser cannot preview this format directly; click Process Image to decode it on the server.`, "info");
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
      type: "button",
      class: "sample-card",
      "data-sample-id": s.id,
      "aria-pressed": "false",
      title: s.description,
      onclick: () => selectSample(s),
    },
    h("img", { src: s.url, alt: `${s.label} sample`, loading: "lazy" }),
    h("div", { class: "sample-meta" },
      h("strong", { text: s.label }),
      h("span", { class: "faint", text: `${s.category} · ${s.mode}` })))));
    // Pre-select the sneaker or architecture sample for instant readiness (without auto-running heavy compute).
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
  showSourcePreview({
    url: s.url, isBlob: false, name: `${s.label} (sample)`,
    w: s.width, h: s.height, bytes: s.file_bytes, modeText: s.mode,
  });
  if (notify) toast(`Selected sample "${s.label}". Click Process Image to run.`, "info");
}

// ------------------------------------------------------------------ controls
$$('input[name="method"]', el.form).forEach((r) => r.addEventListener("change", syncMethodUI));
el.rankRange.addEventListener("input", () => setRank(el.rankRange.value));
el.rankNum.addEventListener("input", () => {
  const v = Number(el.rankNum.value);
  if (Number.isFinite(v) && v >= 1) setRank(v);
});
$$("#ic-presets .kbtn").forEach((b) => {
  b.addEventListener("click", () => {
    const pv = presetValues(maxRankForCurrent());
    setRank(pv[b.dataset.preset]);
  });
});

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
  clear(el.errorSlot);
  highlightSampleCard(null);
  const svdRadio = $('input[name="method"][value="svd"]', el.form);
  if (svdRadio) svdRadio.checked = true;
  el.aspectPad.checked = false;
  el.invert.checked = false;
  syncMethodUI();
  setRank(50);
  toast("Image Compression Studio reset.", "info");
});

// ------------------------------------------------------------------ submit
function buildRequestPayload() {
  const k = Number(el.rankNum.value);
  const mx = maxRankForCurrent();
  if (!Number.isInteger(k) || k < 1 || k > mx) {
    throw new Error(`Enter a whole rank between 1 and ${mx}.`);
  }
  const params = {
    method: S.method,
    rank: k,
    aspect_pad: el.aspectPad.checked,
    invert: el.invert.checked,
  };
  if (S.file) {
    const fd = new FormData();
    fd.append("file", S.file, S.file.name);
    fd.append("method", params.method);
    fd.append("rank", String(params.rank));
    fd.append("aspect_pad", String(params.aspect_pad));
    fd.append("invert", String(params.invert));
    return { body: fd, isFormData: true, params };
  }
  if (S.sampleId) {
    return { body: { sample_id: S.sampleId, ...params }, isFormData: false, params };
  }
  throw new Error("Upload an image file or choose a sample photograph first.");
}

el.form.addEventListener("submit", async (e) => {
  e.preventDefault();
  if (S.running) return;
  clear(el.errorSlot);
  let req;
  try {
    req = buildRequestPayload();
  } catch (err) {
    clear(el.errorSlot).append(errorNotice(err));
    toast(err.message, "warn");
    return;
  }
  setBusy(true, S.method === "svd"
    ? `Computing exact truncated SVD (rank ${req.params.rank})…`
    : `Running Fashion-MNIST PCA reconstruction (k=${req.params.rank})…`);
  try {
    const res = await apiPost("/api/images/compress", req.body);
    S.result = res.data;
    S.lastJob = { ...req.params, sampleId: S.sampleId, file: S.file };
    renderResult(res.data, res.metadata, res.warnings || []);
    (res.warnings || []).forEach((w) => toast(w, "warn"));
    toast(`Done in ${fmt.sec(res.data.timing?.total_seconds)}.`, "success");
  } catch (err) {
    clear(el.errorSlot).append(errorNotice(err, { onRetry: err.code === "busy" || err.code === "rate_limited" ? () => el.form.requestSubmit() : null }));
    toast(err.message, "error");
  } finally {
    setBusy(false);
  }
});

// ------------------------------------------------------------------ rendering
function renderResult(r, meta, warnings) {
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

  // Sync preview metadata/thumbnail from server-decoded dimensions (essential for TIFF/TGA/PPM/JP2/etc.).
  if (r.images.original_display && (!el.sourcePreview.getAttribute("src") || S.origW === 0)) {
    el.sourcePreview.src = r.images.original_display;
    el.sourcePreview.hidden = false;
  }
  if (!isFashion) {
    S.origW = dOrig.width;
    S.origH = dOrig.height;
    S.procW = dProc.width;
    S.procH = dProc.height;
    S.isGray = dProc.channels === 1;
    el.sourceDims.textContent = `${fmt.int(dOrig.width)} × ${fmt.int(dOrig.height)} px · ${dOrig.format} (${dOrig.mode})`;
    updateResizeNotice();
    setRank(rk.selected);
  } else if (S.origW === 0) {
    S.origW = dOrig.width;
    S.origH = dOrig.height;
    el.sourceDims.textContent = `${fmt.int(dOrig.width)} × ${fmt.int(dOrig.height)} px · ${dOrig.format} (${dOrig.mode})`;
  }

  resultBar($("#ic-resultbar"), { ...r, timing: r.timing }, { ...meta, custom_dataset: !meta.is_sample });
  clear($("#ic-warnings")).append(...warnings.map((w) => h("div", { class: "notice warn", role: "status", style: "margin-top:8px" }, icon("alert"), h("p", { text: w }))));

  $("#ic-view-title").textContent = `${r.method_label} · rank k = ${fmt.int(rk.selected)}`;
  $("#ic-equation").textContent = r.equation;

  // Side-by-side images
  const sideGrid = $("#ic-side-grid");
  sideGrid.classList.toggle("has-four", isFashion);
  const imgOrig = $("#ic-img-orig"), imgIn = $("#ic-img-model-input"), imgRec = $("#ic-img-recon"), imgHeat = $("#ic-img-heat");
  imgOrig.src = r.images.original_display;
  imgRec.src = r.images.reconstruction;
  imgHeat.src = r.images.error_heatmap;
  imgRec.classList.toggle("pixelated", isFashion);
  imgHeat.classList.toggle("pixelated", isFashion);
  $("#ic-fig-model-input").hidden = !isFashion;
  if (isFashion) imgIn.src = r.images.model_input;

  $("#ic-cap-orig").textContent = isFashion
    ? `${fmt.int(dOrig.width)} × ${fmt.int(dOrig.height)} px (${dOrig.format})`
    : `${fmt.int(dProc.width)} × ${fmt.int(dProc.height)} px (${dProc.mode})`;
  $("#ic-cap-recon-title").textContent = `Reconstructed (k=${rk.selected})`;
  $("#ic-cap-recon").textContent = `${fmt.int(dRec.width)} × ${fmt.int(dRec.height)} px · PSNR ${m.psnr_label}`;
  $("#ic-cap-heat").textContent = `max ${m.error_display_max.toFixed(3)}`;
  $("#ic-heat-max").textContent = m.error_display_max.toFixed(3);
  $("#ic-heat-stats").textContent = `mean ${m.error_mean.toFixed(4)} · p95 ${m.error_p95.toFixed(4)} (${r.images.error_scale_note})`;

  // Before / After slider (uses identical dimensions so images overlay precisely)
  const baBefore = $("#ic-ba-before"), baAfter = $("#ic-ba-after");
  baBefore.src = isFashion ? r.images.model_input : r.images.original_display;
  baAfter.src = r.images.reconstruction;
  baBefore.classList.toggle("pixelated", isFashion);
  baAfter.classList.toggle("pixelated", isFashion);
  $("#ic-ba-label-l").textContent = isFashion ? "Model input (28×28)" : "Original";
  $("#ic-ba-label-r").textContent = `Reconstructed (k=${rk.selected})`;
  $("#ic-slider-note").textContent = isFashion
    ? "Comparing the 28×28 grayscale model input (left) with its PCA reconstruction (right) on the same pixel grid."
    : "Drag the divider or use the slider below (keyboard arrow keys supported) to compare the processed original (left) with the SVD reconstruction (right).";
  setSliderSplit(Number(el.baRange.value) || 50);

  // Zoom view
  el.zoomOrig.src = isFashion ? r.images.model_input : r.images.original_display;
  el.zoomRecon.src = r.images.reconstruction;
  $("#ic-zoom-orig-label").textContent = isFashion ? "Model input (28×28)" : "Original";
  $("#ic-zoom-recon-label").textContent = `Reconstructed (k=${rk.selected})`;
  applyZoom();

  // KPI strip
  const rankNote = rk.original_matrix_rank !== null
    ? `of max ${fmt.int(rk.max_possible)} (matrix rank ${fmt.int(rk.original_matrix_rank)})`
    : `of ${fmt.int(rk.max_possible)} fitted PCs (784 features)`;
  const ratioValue = st.reduces_scalar_count
    ? `${st.estimated_scalar_ratio.toFixed(2)}×`
    : `${st.estimated_scalar_ratio.toFixed(2)}× (larger)`;

  kpiStrip($("#ic-kpis"), [
    { label: "Original upload", value: `${fmt.int(dOrig.width)}×${fmt.int(dOrig.height)}`, unit: "px", note: `${dOrig.format} · ${fmtBytes(st.original_upload_bytes)}` },
    { label: "Processed / output", value: `${fmt.int(dRec.width)}×${fmt.int(dRec.height)}`, unit: "px", note: isFashion ? "resized to 28×28 grayscale" : `preserved (${dRec.mode}, ${dRec.channels} ch)` },
    { label: "Selected rank", value: fmt.int(rk.selected), note: rankNote },
    { label: isFashion ? "Model variance" : "Retained energy", value: fmt.pct(m.retained_energy, 2), note: isFashion ? "Fashion-MNIST training set" : "Frobenius norm² ratio" },
    { label: "MSE (unclipped)", value: fmt.mse(m.mse), note: `0–1 scale · RMSE ${m.rmse.toFixed(4)}` },
    { label: "PSNR", value: m.psnr_infinite ? "∞ dB" : `${m.psnr_db.toFixed(2)}`, unit: m.psnr_infinite ? "" : "dB", note: m.psnr_infinite ? "exact match (MSE ≈ 0)" : "unclipped, 0–1 range" },
    { label: "SSIM", value: fmt.num(m.ssim, 4), note: "Gaussian 11×11, unclipped" },
    { label: "Est. scalar ratio", value: ratioValue, note: `${st.estimated_scalar_change_pct >= 0 ? "-" : "+"}${Math.abs(st.estimated_scalar_change_pct).toFixed(1)}% scalars`, info: st.formula },
    { label: "Processing time", value: fmt.sec(r.timing.total_seconds), note: `compute ${fmt.sec(r.timing.compute_seconds)}` },
  ]);

  // Quality comparison table: unclipped vs display-clipped
  const qRows = [
    ["MSE (0–1 scale)", fmt.mse(m.mse), fmt.mse(mc.mse)],
    ["RMSE (0–1 scale)", m.rmse.toFixed(6), mc.rmse.toFixed(6)],
    ["MSE (0–255 scale)", m.mse_255_scale.toFixed(3), mc.mse_255_scale.toFixed(3)],
    ["RMSE (0–255 scale)", m.rmse_255_scale.toFixed(3), mc.rmse_255_scale.toFixed(3)],
    ["PSNR", m.psnr_label, mc.psnr_label],
    ["SSIM", m.ssim.toFixed(5), mc.ssim.toFixed(5)],
    ["Values clipped for display", `${fmt.int(m.pixels_clipped_for_display)} / ${fmt.int(m.total_values)}`, "applied"],
  ];
  if (rk.channel_ranks) {
    qRows.push(["Matrix rank per channel", Object.entries(rk.channel_ranks).map(([c, v]) => `${c}=${v}`).join(", "), "—"]);
  }
  if (m.retained_energy_per_channel) {
    qRows.push(["Energy kept per channel", Object.entries(m.retained_energy_per_channel).map(([c, v]) => `${c}=${(v * 100).toFixed(2)}%`).join(", "), "—"]);
  }
  clear($("#ic-quality-table")).append(table(["Metric", "Unclipped (exact)", "Display-clipped [0, 1]"], qRows, { rightFrom: 1 }));
  $("#ic-quality-note").textContent = "DimenLab reports unclipped metrics as the primary scientific measurement so out-of-range values are never hidden.";

  // Storage table: honest distinction between math compression & actual file size
  const statusBadge = (reduces) => h("span", { class: `badge ${reduces ? "live" : "warn-badge"}`, text: reduces ? "Smaller" : "Larger" });
  const sRows = [
    ["Original uploaded file", fmtBytes(st.original_upload_bytes), "baseline", "—"],
    ["Processed PNG (metadata stripped)", fmtBytes(st.processed_png_bytes), "lossless PNG", "—"],
    ["Reconstructed PNG (actual file)", fmtBytes(st.reconstructed_png_bytes), st.actual_png_vs_upload_ratio ? `${st.actual_png_vs_upload_ratio.toFixed(2)}× vs upload` : "N/A", statusBadge(st.reduces_actual_file_vs_upload)],
    ["Original pixel scalars", fmt.int(st.original_scalars), "H × W × C", "—"],
    ["Low-rank scalars (math estimate)", fmt.int(st.low_rank_scalars), `${st.estimated_scalar_ratio.toFixed(2)}× (${st.estimated_scalar_change_pct >= 0 ? "saves" : "adds"} ${Math.abs(st.estimated_scalar_change_pct).toFixed(1)}%)`, statusBadge(st.reduces_scalar_count)],
    ["Raw 8-bit pixel array (uint8)", fmtBytes(st.original_uint8_bytes), "1 byte / scalar", "—"],
    ["Low-rank factors (float32)", fmtBytes(st.low_rank_float32_bytes), `${st.estimated_float32_vs_uint8_ratio.toFixed(2)}× vs uint8`, statusBadge(st.reduces_vs_uint8_as_float32)],
    ["Low-rank factors (float16, theoretical)", fmtBytes(st.low_rank_float16_bytes), "2 bytes / scalar", statusBadge(st.low_rank_float16_bytes < st.original_uint8_bytes)],
  ];
  clear($("#ic-storage-table")).append(table(["Representation", "Size", "Ratio / formula", "vs baseline"], sRows, { rightFrom: 1 }));
  $("#ic-storage-note").textContent = `${st.formula}. ${st.note}`;

  // Spectrum chart (SVD only)
  const spPanel = $("#ic-spectrum-panel");
  spPanel.hidden = !r.spectrum;
  if (r.spectrum) drawSpectrum(r);

  // Storage bar chart
  drawStorageChart(st);

  // Notes
  clear($("#ic-notes")).append(...(r.notes || []).map((n) => h("li", { text: n })));

  // Export actions
  exportBar($("#ic-exports"), () => S.result, ["config_json", "metrics_json", "metrics_csv", "report"], {
    config_json: { label: "Experiment report (JSON)" },
  });

  // Download buttons
  $("#ic-dl-png").onclick = () => {
    const uri = r.images.reconstruction_download_png || r.images.reconstruction;
    saveBlob(dataUriToBlob(uri), `dimenlab_${r.method}_k${rk.selected}_${dRec.width}x${dRec.height}.png`);
    toast(`Saved reconstructed PNG (${dRec.width}×${dRec.height} px, metadata stripped).`, "success");
  };
  $("#ic-dl-npz").onclick = async (ev) => {
    const btn = ev.currentTarget;
    btn.disabled = true;
    try {
      const job = S.lastJob;
      if (!job) return;
      let name;
      if (job.file) {
        const fd = new FormData();
        fd.append("file", job.file, job.file.name);
        fd.append("method", job.method);
        fd.append("rank", String(job.rank));
        fd.append("aspect_pad", String(job.aspect_pad));
        fd.append("invert", String(job.invert));
        name = await downloadCompressedNpz(fd, true);
      } else {
        name = await downloadCompressedNpz({
          sample_id: job.sampleId, method: job.method, rank: job.rank,
          aspect_pad: job.aspect_pad, invert: job.invert,
        }, false);
      }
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
  if (!sp) return;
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
    const sers = Object.entries(sp.cumulative_energy_per_channel).map(([name, arr]) => ({
      name: `${name} cumulative energy`, x: sp.ranks, y: arr.map((v) => v * 100), color: chColor[name],
    }));
    lines($("#ic-chart-spectrum"), {
      series: sers, xTitle: "Rank k", yTitle: "Retained energy (%)", yRange: [0, 102], extra: shapes, filename: "dimenlab-svd-energy",
    });
    $("#ic-chart-spectrum-caption").textContent = `Dashed cyan line: selected k=${sp.selected_rank} (${fmt.pct(r.metrics.retained_energy, 2)} total energy). Dotted grey line: break-even rank k=${r.rank.break_even_rank} where k(H+W+1) = H×W.`;
  } else {
    const sers = Object.entries(sp.singular_values).map(([name, arr]) => ({
      name: `${name} singular values`, x: sp.ranks, y: arr.map((v) => Math.max(v, 1e-6)), color: chColor[name],
    }));
    lines($("#ic-chart-spectrum"), {
      series: sers, xTitle: "Singular value index", yTitle: "Singular value (log scale)", logY: true, extra: shapes, filename: "dimenlab-svd-spectrum",
    });
    $("#ic-chart-spectrum-caption").textContent = "Rapid drop means a few rank-1 components capture most visual structure. Dashed line marks selected rank k.";
  }
}

function drawStorageChart(st) {
  const labels = ["Original upload", "Processed PNG", "Recon PNG", "Raw uint8", "Factors float32"];
  const values = [st.original_upload_bytes, st.processed_png_bytes, st.reconstructed_png_bytes, st.original_uint8_bytes, st.low_rank_float32_bytes].map((b) => Number((b / 1024).toFixed(1)));
  const colors = [seriesColor(0), seriesColor(6), st.reduces_actual_file_vs_upload ? seriesColor(2) : seriesColor(1), seriesColor(3), st.reduces_vs_uint8_as_float32 ? seriesColor(2) : seriesColor(7)];
  bar($("#ic-chart-storage"), {
    x: labels, y: values, colors, yTitle: "Size (KB)", hoverFmt: "%{y:.1f} KB", text: values.map((v) => `${v} KB`), filename: "dimenlab-storage-comparison",
  });
  $("#ic-chart-storage-caption").textContent = "Teal indicates a smaller size than its corresponding baseline (reconstructed PNG vs upload; float32 factors vs raw uint8 pixels).";
}

// ------------------------------------------------------------------ interactive tabs, slider, zoom
initTabs($("#ic-view-tabs"), () => { if (S.result) resizeAll(el.output); });
$$('input[name="ic-spec-mode"]').forEach((r) => r.addEventListener("change", () => { if (S.result) drawSpectrum(S.result); }));

function setSliderSplit(pct) {
  const clamped = Math.max(0, Math.min(100, pct));
  el.baClip.style.clipPath = `inset(0 ${100 - clamped}% 0 0)`;
  el.baDivider.style.left = `${clamped}%`;
  el.baRange.value = String(Math.round(clamped));
  el.baOut.textContent = `${Math.round(clamped)}%`;
}
el.baRange.addEventListener("input", () => setSliderSplit(Number(el.baRange.value)));

let dragging = false;
function dragTo(clientX) {
  const rect = el.baStage.getBoundingClientRect();
  if (!rect.width) return;
  setSliderSplit(((clientX - rect.left) / rect.width) * 100);
}
el.baStage.addEventListener("pointerdown", (e) => {
  dragging = true;
  el.baStage.setPointerCapture?.(e.pointerId);
  dragTo(e.clientX);
});
el.baStage.addEventListener("pointermove", (e) => { if (dragging) dragTo(e.clientX); });
el.baStage.addEventListener("pointerup", () => { dragging = false; });
el.baStage.addEventListener("pointercancel", () => { dragging = false; });

function applyZoom() {
  const checked = $$('input[name="ic-zoom"]').find((x) => x.checked);
  const z = checked ? Number(checked.value) : 1;
  const pix = el.zoomPix.checked;
  for (const img of [el.zoomOrig, el.zoomRecon]) {
    img.style.width = `${z * 100}%`;
    img.classList.toggle("pixelated", pix);
  }
}
$$('input[name="ic-zoom"]').forEach((r) => r.addEventListener("change", applyZoom));
el.zoomPix.addEventListener("change", applyZoom);

let syncingScroll = false;
function bindSyncScroll(a, b) {
  a.addEventListener("scroll", () => {
    if (syncingScroll) return;
    syncingScroll = true;
    b.scrollLeft = a.scrollLeft;
    b.scrollTop = a.scrollTop;
    syncingScroll = false;
  });
}
bindSyncScroll(el.zoomLeft, el.zoomRight);
bindSyncScroll(el.zoomRight, el.zoomLeft);

// Init
syncMethodUI();
loadSamples();
