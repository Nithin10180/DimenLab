/* DimenLab v3.0.0 — Image Restoration Studio.
   Classical CV only (NumPy, SciPy, Pillow). Zero inline scripts, zero innerHTML,
   in-memory processing, strict privacy (metadata-only history, no images or filenames saved). */

import { $, $$, clear, config, fmt, h, icon, toast } from "./app.js";
import { apiGet, apiPost, imageStudioRequest } from "./api.js";
import {
  buildComparisonPngDataUri,
  buildFilename,
  cleanFilename,
  downloadClientZip,
  downloadDataUri,
  renderDownloadBar,
  safeCsvString,
} from "./downloads.js";
import { addHistory, renderHistoryPanel } from "./history.js";

const MAX_UNDO = 10;

const state = {
  tool: "clarity",
  sourceFile: null,      // File | Blob
  sourceSampleId: null,  // string | null
  sourceLabel: "",
  originalPreviewUri: null,
  originalDims: null,
  currentResult: null,   // API response data from /api/restore/apply or /auto
  diagnostics: null,
  view: "enhanced",      // original | enhanced | sbs | divider | diff
  zoom: null,            // null = fit, number = scale multiplier (1.0 = 100%)
  dividerPct: 50,
  pipeline: [],          // chained step dicts
  undoStack: [],         // [{ label, result, pipeline }]
  redoStack: [],
  busy: false,
  batchAbort: null,
  batchOk: [],           // [{ filename, dataUri, dims, bytes, op }]
  samples: [],
  maxBatch: config.max_batch_images || 8,
};

function bindRange(id, digits = 2) {
  const el = $(`#${id}`);
  const out = $(`#${id}-out`);
  if (!el || !out) return;
  const sync = () => {
    const v = Number(el.value);
    out.textContent = digits === 0 ? String(Math.round(v)) : v.toFixed(digits);
  };
  el.addEventListener("input", sync);
  sync();
}

function setBusy(busy, msg = "Processing in memory…") {
  state.busy = busy;
  const p = $("#rs-progress");
  if (p) p.hidden = !busy;
  const pt = $("#rs-progress-text");
  if (pt) pt.textContent = msg;
  for (const id of ["cl-clarity-run", "db-apply", "auto-run", "auto-analyze", "dn-apply", "up-apply", "cl-apply", "od-apply", "rs-pipe-run"]) {
    const b = $(`#${id}`);
    if (b) b.disabled = busy;
  }
}

function ensureSource() {
  if (!state.sourceFile && !state.sourceSampleId) {
    toast("Upload an image or load a sample photo first.", "warn");
    return false;
  }
  return true;
}

function buildFormData(extraParams = {}) {
  const fd = new FormData();
  const payload = {
    output_format: $("#rs-format").value,
    quality: Number($("#rs-quality").value || 92),
    ...extraParams,
  };
  if (state.sourceFile) {
    fd.append("file", state.sourceFile, state.sourceFile.name || "upload.png");
    fd.append("params", JSON.stringify(payload));
  } else if (state.sourceSampleId) {
    payload.sample_id = state.sourceSampleId;
    fd.append("params", JSON.stringify(payload));
  }
  return fd;
}

function formatBytes(n) {
  if (n === null || n === undefined || !Number.isFinite(Number(n))) return "—";
  const v = Number(n);
  if (v < 1024) return `${v} B`;
  if (v < 1024 * 1024) return `${(v / 1024).toFixed(1)} KB`;
  return `${(v / (1024 * 1024)).toFixed(2)} MB`;
}

function getClarityStep() {
  const checked = $$('input[name="cl-mode"]').find((r) => r.checked);
  return { op: "clarity", mode: checked ? checked.value : "natural" };
}

async function convertDataUri(dataUri, mime, quality = 0.92) {
  const im = await new Promise((res, rej) => {
    const img = new Image();
    img.onload = () => res(img);
    img.onerror = () => rej(new Error("Could not encode alternate format."));
    img.src = dataUri;
  });
  const c = document.createElement("canvas");
  c.width = im.naturalWidth;
  c.height = im.naturalHeight;
  const ctx = c.getContext("2d");
  if (mime === "image/jpeg") {
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, c.width, c.height);
  }
  ctx.drawImage(im, 0, 0);
  return c.toDataURL(mime, quality);
}

// ------------------------------------------------------------------ step builders
function getDeblurStep() {
  const preset = $("#db-preset").value;
  return {
    op: "deblur",
    preset,
    method: $("#db-method").value,
    blur_type: $("#db-blur-type").value,
    blur_radius: Number($("#db-radius").value),
    kernel_size: Number($("#db-ksize").value),
    motion_length: Number($("#db-mlen").value),
    motion_angle: Number($("#db-mangle").value),
    regularization: Number($("#db-reg").value),
    iterations: Number($("#db-iters").value),
    strength: Number($("#db-strength").value),
  };
}

function getDenoiseStep() {
  return {
    op: "denoise",
    method: $("#dn-method").value,
    preset: $("#dn-preset").value,
    strength: Number($("#dn-strength").value),
  };
}

function getUpscaleStep() {
  const sc = $("#up-scale").value;
  const s = {
    op: "upscale",
    scale: sc,
    method: $("#up-method").value,
    sharpen: Number($("#up-sharpen").value),
  };
  if (sc === "custom") {
    const w = Number($("#up-w").value || 0);
    const ht = Number($("#up-h").value || 0);
    if (w >= 16) s.width = Math.round(w);
    if (ht >= 16) s.height = Math.round(ht);
  }
  return s;
}

function getColorStep() {
  return {
    op: "color",
    exposure: Number($("#cl-exposure").value),
    brightness: Number($("#cl-brightness").value),
    contrast: Number($("#cl-contrast").value),
    gamma: Number($("#cl-gamma").value),
    shadows: Number($("#cl-shadows").value),
    highlights: Number($("#cl-highlights").value),
    histogram_eq: Number($("#cl-histeq").value),
    clahe: Number($("#cl-clahe").value),
    white_balance: Number($("#cl-wb").value),
    saturation: Number($("#cl-sat").value),
  };
}

function getOldDocStep() {
  if ($("#od-mode").value === "old_photo") {
    return { op: "old_photo", denoise_strength: Number($("#od-denoise").value) };
  }
  const step = {
    op: "document",
    bg_cleanup: $("#od-bg-clean").checked,
    adaptive_threshold: $("#od-adaptive").checked,
  };
  if ($("#od-persp-on").checked) {
    step.corners = [
      [Number($("#c-tlx").value), Number($("#c-tly").value)],
      [Number($("#c-trx").value), Number($("#c-try").value)],
      [Number($("#c-brx").value), Number($("#c-bry").value)],
      [Number($("#c-blx").value), Number($("#c-bly").value)],
    ];
  }
  return step;
}

// ------------------------------------------------------------------ tabs
function setToolTab(tool) {
  state.tool = tool;
  for (const b of $$(".rtool-tab")) {
    b.setAttribute("aria-selected", String(b.dataset.tool === tool));
  }
  for (const p of $$(".tool-pane")) {
    p.hidden = p.dataset.pane !== tool;
  }
  $("#rs-batch-section").hidden = tool !== "batch";
  $("#rs-demo-section").hidden = tool !== "demo";
  if (tool === "batch") $("#rs-batch-section").scrollIntoView({ behavior: "smooth", block: "nearest" });
  if (tool === "demo") $("#rs-demo-section").scrollIntoView({ behavior: "smooth", block: "nearest" });
}

// ------------------------------------------------------------------ pipeline & undo/redo
function renderPipelineChips() {
  const box = $("#rs-pipeline-box");
  const chips = $("#rs-pipe-chips");
  if (!state.pipeline.length) {
    box.hidden = true;
    clear(chips);
    return;
  }
  box.hidden = false;
  clear(chips);
  state.pipeline.forEach((step, idx) => {
    const lbl = step.op === "clarity" ? `Clarity (${step.mode})`
      : step.op === "deblur" ? `Deblur (${step.preset !== "none" ? step.preset : step.method})`
      : step.op === "denoise" ? `Denoise (${step.method})`
      : step.op === "upscale" ? `Upscale (${step.scale === "custom" ? "custom" : step.scale + "x"})`
      : step.op === "color" ? "Color & Light"
      : step.op === "old_photo" ? "Old Photo"
      : "Document";
    chips.append(h("span", { class: "pchip" },
      `${idx + 1}. ${lbl}`,
      h("button", {
        type: "button",
        "aria-label": `Remove step ${idx + 1}`,
        onclick: () => { state.pipeline.splice(idx, 1); renderPipelineChips(); },
      }, "×")));
  });
}

function queueStep(step) {
  if (state.pipeline.length >= 10) {
    toast("Maximum 10 chained operations per run.", "warn");
    return;
  }
  state.pipeline.push(step);
  renderPipelineChips();
  toast(`Added ${step.op} to pipeline (${state.pipeline.length} steps).`, "info");
}

function pushUndo(label) {
  state.undoStack.push({ label, result: state.currentResult, pipeline: state.pipeline.map((s) => ({ ...s })) });
  if (state.undoStack.length > MAX_UNDO) state.undoStack.shift();
  state.redoStack = [];
  syncUndoButtons();
}

function syncUndoButtons() {
  $("#rs-undo").disabled = !state.undoStack.length;
  $("#rs-redo").disabled = !state.redoStack.length;
  $("#rs-reset").disabled = !state.currentResult && !state.pipeline.length;
}

// ------------------------------------------------------------------ rendering stage
function zoomLabel() {
  return state.zoom === null ? "Fit" : `${Math.round(state.zoom * 100)}%`;
}

function renderStage() {
  const empty = $("#rs-empty");
  const content = $("#rs-stage-content");
  const badgeEl = $("#rs-status-badge");
  const metaEl = $("#rs-stage-meta");
  $("#rs-zoom-out-val").textContent = zoomLabel();

  const origSrc = state.currentResult?.images?.original_preview || state.originalPreviewUri;
  const outSrc = state.currentResult?.images?.output_preview;
  const diffSrc = state.currentResult?.images?.diff_heatmap;

  if (!origSrc) {
    empty.hidden = false;
    content.hidden = true;
    clear(content);
    badgeEl.className = "badge na";
    badgeEl.textContent = "No image loaded";
    metaEl.textContent = `Max working side: ${config.max_restore_dimension || 1024} px (${config.profile || "render"} profile)`;
    return;
  }
  empty.hidden = true;
  content.hidden = false;
  clear(content);

  const dims = state.currentResult?.dimensions?.output;
  if (state.currentResult) {
    const isScaled = state.zoom !== null || (dims && Math.max(dims.width, dims.height) > 1024);
    badgeEl.className = "badge live";
    badgeEl.textContent = isScaled
      ? `Preview (Download is exact ${dims.width}×${dims.height})`
      : `Final Output (${dims.width}×${dims.height})`;
    metaEl.textContent = `${state.currentResult.output_format} · ${state.currentResult.output_bytes_label} · ${state.currentResult.filename}`;
  } else {
    badgeEl.className = "badge na";
    badgeEl.textContent = "Original input";
    metaEl.textContent = state.originalDims ? `${state.originalDims.width}×${state.originalDims.height} px` : state.sourceLabel;
  }

  const effectiveView = state.currentResult ? state.view : "original";
  const scaleStyle = state.zoom !== null ? `width:${Math.round(state.zoom * 100)}%;max-width:none;` : "max-width:100%;";

  if (effectiveView === "original") {
    content.append(h("div", { class: "restore-img-zoom" },
      h("img", { src: origSrc, alt: "Original input image", style: scaleStyle })));
  } else if (effectiveView === "enhanced") {
    content.append(h("div", { class: "restore-img-zoom" },
      h("img", { src: outSrc || origSrc, alt: "Restored output preview", style: scaleStyle })));
  } else if (effectiveView === "diff") {
    if (!diffSrc) {
      content.append(h("div", { class: "notice info" }, icon("info"),
        h("p", { style: "margin:0", text: "Pixel difference heatmap is only available when input and output dimensions match (not after upscaling)." })));
    } else {
      content.append(h("div", { class: "stack", style: "align-items:center;width:100%" },
        h("img", { src: diffSrc, alt: "Absolute pixel difference heatmap", style: `${scaleStyle}border-radius:var(--r-sm);border:1px solid var(--border)` }),
        h("div", { class: "heatmap-legend", style: "width:min(100%,380px)" },
          h("span", { text: "0" }),
          h("div", { class: "heatmap-ramp" }),
          h("span", { text: state.currentResult?.images?.diff_max != null ? `${state.currentResult.images.diff_max.toFixed(3)}` : "max" }))));
    }
  } else if (effectiveView === "sbs") {
    const pL = h("div", { class: "restore-sbs-pane" }, h("img", { src: origSrc, alt: "Original before restoration", style: state.zoom !== null ? `width:${Math.round(state.zoom * 100)}%` : "width:100%" }));
    const pR = h("div", { class: "restore-sbs-pane" }, h("img", { src: outSrc || origSrc, alt: "Restored after processing", style: state.zoom !== null ? `width:${Math.round(state.zoom * 100)}%` : "width:100%" }));
    let syncing = false;
    const syncScroll = (src, dst) => () => {
      if (syncing) return;
      syncing = true;
      const rx = src.scrollWidth > src.clientWidth ? src.scrollLeft / (src.scrollWidth - src.clientWidth) : 0;
      const ry = src.scrollHeight > src.clientHeight ? src.scrollTop / (src.scrollHeight - src.clientHeight) : 0;
      dst.scrollLeft = rx * Math.max(0, dst.scrollWidth - dst.clientWidth);
      dst.scrollTop = ry * Math.max(0, dst.scrollHeight - dst.clientHeight);
      syncing = false;
    };
    pL.addEventListener("scroll", syncScroll(pL, pR));
    pR.addEventListener("scroll", syncScroll(pR, pL));
    content.append(h("div", { class: "restore-sbs" },
      h("figure", {}, h("figcaption", { text: "Original" }), pL),
      h("figure", {}, h("figcaption", { text: dims ? `Enhanced (${dims.width}×${dims.height})` : "Enhanced" }), pR)));
  } else if (effectiveView === "divider") {
    const stage = h("div", { class: "ba-stage" });
    const imgAfter = h("img", { src: outSrc || origSrc, alt: "Enhanced image" });
    const beforeClip = h("div", { class: "ba-before-clip", style: `clip-path:inset(0 ${100 - state.dividerPct}% 0 0)` },
      h("img", { src: origSrc, alt: "Original image" }));
    const divider = h("div", { class: "ba-divider", style: `left:${state.dividerPct}%` }, h("span"));
    const moveTo = (clientX) => {
      const rect = stage.getBoundingClientRect();
      if (!rect.width) return;
      const pct = Math.max(0, Math.min(100, ((clientX - rect.left) / rect.width) * 100));
      state.dividerPct = pct;
      beforeClip.style.clipPath = `inset(0 ${100 - pct}% 0 0)`;
      divider.style.left = `${pct}%`;
    };
    let dragging = false;
    stage.addEventListener("pointerdown", (e) => { dragging = true; stage.setPointerCapture(e.pointerId); moveTo(e.clientX); });
    stage.addEventListener("pointermove", (e) => { if (dragging) moveTo(e.clientX); });
    stage.addEventListener("pointerup", () => { dragging = false; });
    stage.addEventListener("pointercancel", () => { dragging = false; });
    stage.append(imgAfter, beforeClip, divider, h("span", { class: "ba-label ba-label-l", text: "Original" }), h("span", { class: "ba-label ba-label-r", text: "Result" }));
    content.append(h("div", { class: "ba-wrap", style: "width:100%" }, stage));
  }
}

// ------------------------------------------------------------------ right panel metrics & downloads
function renderMetricsAndDownloads() {
  const warnBox = $("#rs-resize-warn");
  const dimsBox = $("#rs-dims-box");
  const autoBox = $("#rs-auto-box");
  const tableBox = $("#rs-metrics-table");
  const dlBox = $("#rs-downloads");
  const elapsedEl = $("#rs-elapsed");

  const r = state.currentResult;
  if (!r) {
    warnBox.hidden = true;
    autoBox.hidden = true;
    elapsedEl.textContent = "—";
    clear(tableBox);
    clear(dlBox);
    if (state.diagnostics) {
      const d = state.diagnostics.diagnostics;
      const u = state.diagnostics.dimensions.original_upload;
      dimsBox.textContent = `Input: ${u.width}×${u.height} px (${u.format}, ${u.mode}) · ${formatBytes(state.diagnostics.upload_bytes)}`;
      if (state.diagnostics.dimensions.was_resized_for_limit) {
        warnBox.hidden = false;
        $("#rs-resize-warn-text").textContent = `Image exceeds ${config.max_restore_dimension} px working limit and will be resized during processing.`;
      }
      const grid = h("div", { class: "restore-metric-list" },
        h("span", { class: "rm-h", text: "Diagnostic" }), h("span", { class: "rm-h", text: "Input" }), h("span", { class: "rm-h", text: "After" }),
        ...[
          ["Brightness", fmt.num(d.brightness, 3), "—"],
          ["Contrast (std)", fmt.num(d.contrast, 3), "—"],
          ["Edge strength", fmt.num(d.edge_strength, 4), "—"],
          ["Laplacian var.", fmt.num(d.laplacian_variance, 5), "—"],
          ["Est. noise", fmt.num(d.estimated_noise, 4), "—"],
          ["Focus tag", d.estimated_blur_level, "—"],
        ].flatMap(([k, a, b]) => [h("span", { class: "rm-k", text: k }), h("span", { class: "rm-v", text: a }), h("span", { class: "rm-v muted", text: b })]));
      tableBox.append(grid);
    } else {
      dimsBox.textContent = "Upload an image or load a sample to inspect diagnostics.";
    }
    return;
  }

  elapsedEl.textContent = fmt.sec(r.timing.total_seconds);
  if (r.dimensions.was_resized_for_limit) {
    warnBox.hidden = false;
    $("#rs-resize-warn-text").textContent =
      `Resized from ${r.dimensions.original_upload.width}×${r.dimensions.original_upload.height} to ${r.dimensions.processed_input.width}×${r.dimensions.processed_input.height} px (profile cap). Output reflects processed resolution.`;
  } else {
    warnBox.hidden = true;
  }

  clear(dimsBox).append(
    h("div", {}, h("strong", { text: "Input: " }), `${r.dimensions.processed_input.width}×${r.dimensions.processed_input.height} px (${formatBytes(r.original_upload_bytes)})`),
    h("div", {}, h("strong", { text: "Output: " }), `${r.dimensions.output.width}×${r.dimensions.output.height} px · ${r.output_format} · ${r.output_bytes_label}`));

  if (r.auto_enhancement) {
    autoBox.hidden = false;
    clear(autoBox).append(
      h("strong", { text: r.auto_enhancement.label }),
      r.auto_enhancement.applied?.length
        ? h("ul", { class: "list-tight small", style: "margin:4px 0 0" }, ...r.auto_enhancement.applied.map((t) => h("li", { text: `Applied: ${t}` })))
        : h("p", { class: "small", style: "margin:4px 0 0", text: "No adjustments needed — image left clean." }),
      r.auto_enhancement.skipped?.length
        ? h("p", { class: "small muted", style: "margin:4px 0 0", text: `Skipped: ${r.auto_enhancement.skipped.join(" · ")}` })
        : null);
  } else {
    autoBox.hidden = true;
  }

  const b = r.metrics_before;
  const a = r.metrics_after;
  clear(tableBox).append(h("div", { class: "restore-metric-list" },
    h("span", { class: "rm-h", text: "Metric" }), h("span", { class: "rm-h", text: "Before" }), h("span", { class: "rm-h", text: "After" }),
    ...[
      ["Brightness", fmt.num(b.brightness, 3), fmt.num(a.brightness, 3)],
      ["Contrast", fmt.num(b.contrast, 3), fmt.num(a.contrast, 3)],
      ["Dyn. range", fmt.num(b.dynamic_range, 3), fmt.num(a.dynamic_range, 3)],
      ["Edge strength", fmt.num(b.edge_strength, 4), fmt.num(a.edge_strength, 4)],
      ["Laplacian var.", fmt.num(b.laplacian_variance, 5), fmt.num(a.laplacian_variance, 5)],
      ["Est. noise", fmt.num(b.estimated_noise, 4), fmt.num(a.estimated_noise, 4)],
      ["Dark clip %", fmt.pctValue(b.dark_clipped_pct, 1), fmt.pctValue(a.dark_clipped_pct, 1)],
      ["Bright clip %", fmt.pctValue(b.bright_clipped_pct, 1), fmt.pctValue(a.bright_clipped_pct, 1)],
    ].flatMap(([k, bv, av]) => [h("span", { class: "rm-k", text: k }), h("span", { class: "rm-v muted", text: bv }), h("span", { class: "rm-v", text: av })])));

  // Universal Download Bar: ALWAYS offer PNG, JPG, WebP + Comparison + Diff + JSON/CSV + Download All (ZIP)
  const baseStem = r.filename.replace(/\.[^.]+$/, "");
  const primaryExt = String(r.output_format || "PNG").toLowerCase() === "jpeg" ? "jpg" : String(r.output_format || "PNG").toLowerCase();
  const formatBtn = (label, ext, mime, isPrimary) => ({
    label,
    filename: `${baseStem}.${ext}`,
    primary: isPrimary,
    iconName: "download",
    get: async () => ({
      dataUri: ext === primaryExt ? r.images.download_data_uri : await convertDataUri(r.images.download_data_uri, mime, 0.92),
    }),
  });
  const dlItems = [
    formatBtn(primaryExt === "png" ? `PNG (${r.output_bytes_label})` : "PNG", "png", "image/png", primaryExt === "png"),
    formatBtn(primaryExt === "jpg" ? `JPG (${r.output_bytes_label})` : "JPG", "jpg", "image/jpeg", primaryExt === "jpg"),
    formatBtn(primaryExt === "webp" ? `WebP (${r.output_bytes_label})` : "WebP", "webp", "image/webp", primaryExt === "webp"),
    {
      label: "Comparison PNG",
      filename: `${baseStem}_Comparison.png`,
      iconName: "columns",
      get: async () => ({ dataUri: await buildComparisonPngDataUri(r.images.original_preview, r.images.output_preview, "Original", `Result (${r.dimensions.output.width}×${r.dimensions.output.height})`) }),
    },
    r.images.diff_heatmap ? {
      label: "Diff Heatmap PNG",
      filename: `${baseStem}_DiffHeatmap.png`,
      iconName: "image",
      get: async () => ({ dataUri: r.images.diff_heatmap }),
    } : null,
    {
      label: "Metrics JSON",
      filename: `${baseStem}_Metrics.json`,
      iconName: "file",
      get: async () => ({
        text: JSON.stringify({
          algorithm: r.algorithm,
          dimensions: r.dimensions,
          output_format: r.output_format,
          output_bytes: r.output_bytes,
          applied_steps: r.applied_steps,
          auto_enhancement: r.auto_enhancement,
          metrics_before: r.metrics_before,
          metrics_after: r.metrics_after,
          metric_caveat: r.metric_caveat,
          timing: r.timing,
        }, null, 2),
        mime: "application/json;charset=utf-8",
      }),
    },
    {
      label: "Metrics CSV",
      filename: `${baseStem}_Metrics.csv`,
      iconName: "file",
      get: async () => ({
        text: safeCsvString(
          ["metric", "before", "after"],
          [
            ["brightness", b.brightness, a.brightness],
            ["contrast", b.contrast, a.contrast],
            ["dynamic_range", b.dynamic_range, a.dynamic_range],
            ["edge_strength", b.edge_strength, a.edge_strength],
            ["laplacian_variance", b.laplacian_variance, a.laplacian_variance],
            ["estimated_noise", b.estimated_noise, a.estimated_noise],
            ["dark_clipped_pct", b.dark_clipped_pct, a.dark_clipped_pct],
            ["bright_clipped_pct", b.bright_clipped_pct, a.bright_clipped_pct],
          ]
        ),
        mime: "text/csv;charset=utf-8",
      }),
    },
  ];
  renderDownloadBar(dlBox, dlItems, { title: "Downloads", subtitle: "Exact final output resolution", zipName: `${baseStem}_Bundle.zip` });
}

// ------------------------------------------------------------------ execution
async function runDiagnostics() {
  if (!state.sourceFile && !state.sourceSampleId) return;
  try {
    const resp = await imageStudioRequest("/api/restore/analyze", buildFormData());
    state.diagnostics = resp.data;
    renderMetricsAndDownloads();
  } catch (err) {
    toast(err?.message || "Could not analyze image.", "error");
  }
}

async function runPipeline(steps, { auto = false, label = "Restoration" } = {}) {
  if (!ensureSource()) return;
  setBusy(true, auto ? "Running rule-based Auto Enhance…" : `Running ${label}…`);
  try {
    const endpoint = auto ? "/api/restore/auto" : "/api/restore/apply";
    const extra = auto ? {} : { pipeline: steps };
    const resp = await imageStudioRequest(endpoint, buildFormData(extra));
    pushUndo(label);
    state.currentResult = resp.data;
    renderStage();
    renderMetricsAndDownloads();
    for (const w of resp.warnings || []) toast(w, "warn", 7000);
    toast(`${label} complete (${resp.data.output_bytes_label}, ${resp.data.output_format}).`, "success");

    // Privacy-safe metadata-only history (zero images, zero filenames!)
    addHistory({
      algorithm: "image_restoration",
      label,
      input_dims: `${resp.data.dimensions.processed_input.width}×${resp.data.dimensions.processed_input.height}`,
      output_dims: `${resp.data.dimensions.output.width}×${resp.data.dimensions.output.height}`,
      params: { steps: (resp.data.applied_steps || []).map((s) => s.op).join("→") || (auto ? "auto" : "none"), format: resp.data.output_format },
      metrics: {
        laplacian_before: resp.data.metrics_before.laplacian_variance,
        laplacian_after: resp.data.metrics_after.laplacian_variance,
        noise_before: resp.data.metrics_before.estimated_noise,
        noise_after: resp.data.metrics_after.estimated_noise,
        output_bytes: resp.data.output_bytes,
      },
      duration_s: resp.data.timing.total_seconds,
    });
    renderHistoryPanel($("#restore-history"), { filterAlgo: "image_restoration" });
  } catch (err) {
    toast(err?.message || "Restoration failed.", "error");
  } finally {
    setBusy(false);
    syncUndoButtons();
  }
}

// ------------------------------------------------------------------ file / sample / clipboard loading
function loadFile(file) {
  if (!file) return;
  state.sourceFile = file;
  state.sourceSampleId = null;
  state.sourceLabel = "Uploaded photo";
  state.currentResult = null;
  state.diagnostics = null;
  state.undoStack = [];
  state.redoStack = [];
  state.pipeline = [];
  renderPipelineChips();
  syncUndoButtons();

  const reader = new FileReader();
  reader.onload = () => {
    state.originalPreviewUri = String(reader.result);
    const im = new Image();
    im.onload = () => { state.originalDims = { width: im.naturalWidth, height: im.naturalHeight }; renderStage(); };
    im.src = state.originalPreviewUri;
    runDiagnostics();
  };
  reader.readAsDataURL(file);
}

async function loadSample(sampleId) {
  const meta = state.samples.find((s) => s.id === sampleId) || state.samples[0];
  if (!meta) { toast("No built-in samples found.", "warn"); return; }
  state.sourceFile = null;
  state.sourceSampleId = meta.id;
  state.sourceLabel = meta.label;
  state.originalPreviewUri = meta.url || meta.preview_url || "";
  state.originalDims = meta.width && meta.height ? { width: meta.width, height: meta.height } : null;
  state.currentResult = null;
  state.diagnostics = null;
  state.undoStack = [];
  state.redoStack = [];
  state.pipeline = [];
  renderPipelineChips();
  syncUndoButtons();
  renderStage();
  toast(`Loaded sample: ${meta.label}`, "info");
  runDiagnostics();
}

// ------------------------------------------------------------------ batch processing
async function runBatch() {
  const input = $("#bt-files");
  const files = [...(input.files || [])];
  if (!files.length) { toast("Select at least one image for batch processing.", "warn"); return; }
  if (files.length > state.maxBatch) {
    toast(`Capped at ${state.maxBatch} images per batch on this profile.`, "warn");
    files.length = state.maxBatch;
  }

  const op = $("#bt-op").value;
  const ctrl = new AbortController();
  state.batchAbort = ctrl;
  state.batchOk = [];
  const okRows = [];
  const errRows = [];

  $("#bt-run").disabled = true;
  $("#bt-cancel").disabled = false;
  $("#bt-zip").disabled = true;
  $("#bt-progress").hidden = false;
  $("#bt-summary").hidden = false;

  const paintBatch = () => {
    clear($("#bt-summary")).append(
      h("div", { class: "stat" }, h("b", { text: String(files.length) }), h("span", { text: "Total queued" })),
      h("div", { class: "stat" }, h("b", { class: "batch-row-ok", text: String(okRows.length) }), h("span", { text: "Succeeded" })),
      h("div", { class: "stat" }, h("b", { class: "batch-row-err", text: String(errRows.length) }), h("span", { text: "Failed" })));

    const wrap = clear($("#bt-results"));
    if (okRows.length) {
      wrap.append(h("h3", { style: "margin:10px 0 6px", text: "Successful outputs" }),
        h("div", { class: "tablewrap" }, h("table", { class: "table" },
          h("thead", {}, h("tr", {}, h("th", { text: "Output file" }), h("th", { text: "Dims" }), h("th", { class: "num", text: "Size" }), h("th", { text: "Action" }))),
          h("tbody", {}, ...okRows.map((it) => h("tr", {},
            h("td", { class: "mono small", text: it.filename }),
            h("td", { class: "mono small", text: it.dims }),
            h("td", { class: "num mono small", text: formatBytes(it.bytes) }),
            h("td", {}, h("button", { type: "button", class: "btn btn-sm", onclick: () => downloadDataUri(it.dataUri, it.filename) }, icon("download"), "Save"))))))));
    }
    if (errRows.length) {
      wrap.append(h("h3", { style: "margin:10px 0 6px", text: "Failed files" }),
        h("div", { class: "tablewrap" }, h("table", { class: "table" },
          h("thead", {}, h("tr", {}, h("th", { text: "Item" }), h("th", { text: "Reason" }))),
          h("tbody", {}, ...errRows.map((e) => h("tr", {},
            h("td", { class: "small", text: e.label }),
            h("td", { class: "small batch-row-err", text: e.reason })))))));
    }
    $("#bt-zip").disabled = okRows.length === 0;
  };

  for (let i = 0; i < files.length; i++) {
    if (ctrl.signal.aborted) break;
    const f = files[i];
    $("#bt-progress-text").textContent = `Processing ${i + 1} of ${files.length} sequentially…`;
    const fd = new FormData();
    fd.append("file", f, f.name);
    let url = "/api/restore/apply";
    let params = { output_format: "png", quality: 90, pipeline: [] };
    if (op === "auto_enhance") { url = "/api/restore/auto"; params = { output_format: "png", quality: 92 }; }
    else if (op === "deblur_mild") params.pipeline = [{ op: "deblur", preset: "mild_blur" }];
    else if (op === "deblur_motion") params.pipeline = [{ op: "deblur", preset: "motion_blur" }];
    else if (op === "sharpen") params.pipeline = [{ op: "deblur", method: "edge_sharpen", strength: 1.0 }];
    else if (op === "svd_compress") { url = "/api/images/compress"; params = { method: "svd", rank: 50, color_mode: "rgb" }; }
    else if (op === "resize_50") { url = "/api/images/utility"; params = { resize_mode: "percent", percent: 50, output_format: "png" }; }
    else if (op === "to_webp") { url = "/api/images/utility"; params = { output_format: "webp", quality: 88 }; }
    else if (op === "to_jpeg") { url = "/api/images/utility"; params = { output_format: "jpeg", quality: 90 }; }
    else if (op === "to_png") { url = "/api/images/utility"; params = { output_format: "png" }; }
    fd.append("params", JSON.stringify(params));

    try {
      const resp = await fetch(url, { method: "POST", body: fd, signal: ctrl.signal, credentials: "same-origin" });
      const body = await resp.json();
      if (!resp.ok || !body?.success) throw new Error(body?.error?.message || `HTTP ${resp.status}`);
      const d = body.data;
      let uri = d.images?.download_data_uri || d.images?.reconstruction_download_png || d.images?.reconstruction || d.download_data_uri;
      let outName = d.filename;
      let dims = "";
      let sz = d.output_bytes || 0;
      if (op === "svd_compress") {
        const w = d.dimensions?.reconstructed?.width || d.dimensions?.processed?.width || 0;
        const ht = d.dimensions?.reconstructed?.height || d.dimensions?.processed?.height || 0;
        outName = buildFilename("SVD", "Rank50", `${w}x${ht}`, "png");
        dims = `${w}×${ht}`;
        sz = d.storage?.reconstructed_png_bytes || 0;
        uri = d.images?.reconstruction_download_png || d.images?.reconstruction;
      } else if (op === "resize_50" || op.startsWith("to_")) {
        const w = d.output_dimensions?.width || 0;
        const ht = d.output_dimensions?.height || 0;
        dims = `${w}×${ht}`;
        sz = d.output_bytes || 0;
        outName = d.filename || buildFilename("Convert", op, dims, String(d.output_format || "png").toLowerCase());
        uri = d.download_data_uri;
      } else {
        dims = `${d.dimensions.output.width}×${d.dimensions.output.height}`;
      }
      const uniqueName = cleanFilename(`Batch${i + 1}_${outName}`);
      okRows.push({ filename: uniqueName, dataUri: uri, dims, bytes: sz, op });
      state.batchOk = okRows;
    } catch (err) {
      if (err && err.name === "AbortError") {
        errRows.push({ label: `Item #${i + 1}`, reason: "Cancelled by user" });
        break;
      }
      errRows.push({ label: `Item #${i + 1}`, reason: err?.message || "Processing error" });
    }
    paintBatch();
  }

  $("#bt-progress").hidden = true;
  $("#bt-run").disabled = false;
  $("#bt-cancel").disabled = true;
  state.batchAbort = null;
  toast(`Batch finished: ${okRows.length} succeeded, ${errRows.length} failed.`, okRows.length ? "success" : "warn");
}

// ------------------------------------------------------------------ synthetic degradation demo
async function runDemo() {
  const btn = $("#dm-run");
  btn.disabled = true;
  const out = $("#dm-output");
  out.hidden = false;
  clear(out).append(h("div", { class: "progress-bar" }, h("div", { class: "progress-fill" })),
    h("p", { class: "small muted", text: "Degrading clean sample & measuring full-reference restoration…" }));
  try {
    const btype = $("#dm-blur").value;
    const rad = Number($("#dm-radius").value);
    const body = await apiPost("/api/restore/demo", {
      sample_id: $("#dm-sample").value || "cat",
      blur_type: btype,
      blur_radius: btype === "gaussian" ? rad : 1.5,
      motion_length: btype === "motion" ? Math.max(3, Math.round(rad * 6) | 1) : 11,
      motion_angle: 0,
      noise_sigma: Number($("#dm-noise").value),
      restore_method: $("#dm-method").value,
      regularization: Number($("#dm-reg").value),
      iterations: 12,
    });
    const d = body.data;
    const md = d.metrics_degraded_vs_clean;
    const mr = d.metrics_restored_vs_clean;
    const dlHost = h("div");
    clear(out).append(
      h("div", { class: `notice ${d.improved ? "info" : "warn"}` }, icon(d.improved ? "check" : "alert"),
        h("p", { style: "margin:0", text: d.verdict })),
      h("div", { class: "demo-trio" },
        h("figure", {}, h("img", { src: d.images.clean, alt: "Clean reference sample" }), h("figcaption", { text: "1. Clean reference" })),
        h("figure", {}, h("img", { src: d.images.degraded, alt: "Synthetically degraded sample" }), h("figcaption", { text: "2. Degraded input" })),
        h("figure", {}, h("img", { src: d.images.restored, alt: "Restored sample" }), h("figcaption", { text: `3. Restored (${d.restoration.method})` }))),
      h("div", { class: "tablewrap" }, h("table", { class: "table" },
        h("thead", {}, h("tr", {}, h("th", { text: "Full-reference metric (vs clean)" }), h("th", { class: "num", text: "Degraded" }), h("th", { class: "num", text: "Restored" }), h("th", { class: "num", text: "Delta" }))),
        h("tbody", {},
          h("tr", {}, h("td", { text: "MSE (lower is better)" }), h("td", { class: "num mono", text: fmt.mse(md.mse) }), h("td", { class: "num mono", text: fmt.mse(mr.mse) }), h("td", { class: "num mono", text: d.deltas.mse_delta.toFixed(6) })),
          h("tr", {}, h("td", { text: "RMSE (lower is better)" }), h("td", { class: "num mono", text: fmt.num(md.rmse, 5) }), h("td", { class: "num mono", text: fmt.num(mr.rmse, 5) }), h("td", { class: "num mono", text: (mr.rmse - md.rmse).toFixed(5) })),
          h("tr", {}, h("td", { text: "PSNR (dB, higher is better)" }), h("td", { class: "num mono", text: md.psnr_label || (md.psnr_db != null ? `${Number(md.psnr_db).toFixed(2)} dB` : "Exact") }), h("td", { class: "num mono", text: mr.psnr_label || (mr.psnr_db != null ? `${Number(mr.psnr_db).toFixed(2)} dB` : "Exact") }), h("td", { class: "num mono", text: d.deltas.psnr_delta_db != null ? `${d.deltas.psnr_delta_db >= 0 ? "+" : ""}${Number(d.deltas.psnr_delta_db).toFixed(2)} dB` : "—" })),
          h("tr", {}, h("td", { text: "SSIM (higher is better)" }), h("td", { class: "num mono", text: fmt.num(md.ssim, 4) }), h("td", { class: "num mono", text: fmt.num(mr.ssim, 4) }), h("td", { class: "num mono", text: `${d.deltas.ssim_delta >= 0 ? "+" : ""}${d.deltas.ssim_delta.toFixed(4)}` }))))),
      dlHost);
    const dims = `${d.sample.width}x${d.sample.height}`;
    renderDownloadBar(dlHost, [
      { label: "Clean PNG", filename: buildFilename("Demo_Clean", d.sample.id, dims, "png"), get: async () => ({ dataUri: d.images.clean }) },
      { label: "Degraded PNG", filename: buildFilename("Demo_Degraded", d.degradation.blur_type, dims, "png"), get: async () => ({ dataUri: d.images.degraded }) },
      { label: "Restored PNG", filename: buildFilename("Demo_Restored", d.restoration.method, dims, "png"), primary: true, get: async () => ({ dataUri: d.images.restored }) },
      { label: "Metrics JSON", filename: buildFilename("Demo_Metrics", d.restoration.method, dims, "json"), get: async () => ({ text: JSON.stringify({ ...d, images: undefined }, null, 2), mime: "application/json;charset=utf-8" }) },
    ], { title: "Demo downloads", zipName: buildFilename("Demo_Bundle", d.restoration.method, dims, "zip") });
    addHistory({
      algorithm: "synthetic_restoration_demo",
      label: `Demo: ${d.degradation.blur_type} → ${d.restoration.method}`,
      input_dims: `${d.sample.width}×${d.sample.height}`,
      output_dims: `${d.sample.width}×${d.sample.height}`,
      params: { blur: d.degradation.blur_type, method: d.restoration.method, noise: d.degradation.noise_sigma },
      metrics: { psnr_delta_db: d.deltas.psnr_delta_db, ssim_delta: d.deltas.ssim_delta, improved: d.improved },
      duration_s: d.timing.total_seconds,
    });
    renderHistoryPanel($("#restore-history"), { filterAlgo: "image_restoration" });
  } catch (err) {
    clear(out).append(h("div", { class: "notice error" }, icon("alert"), h("p", { style: "margin:0", text: err?.message || "Demo failed." })));
  } finally {
    btn.disabled = false;
  }
}

// ------------------------------------------------------------------ bootstrap
async function init() {
  const root = $("#restore-root");
  if (!root) return;

  // Bind range readouts
  bindRange("db-radius", 1); bindRange("db-ksize", 0); bindRange("db-mlen", 0); bindRange("db-mangle", 0);
  bindRange("db-reg", 3); bindRange("db-iters", 0); bindRange("db-strength", 2);
  bindRange("dn-strength", 2); bindRange("up-sharpen", 2);
  bindRange("cl-exposure", 2); bindRange("cl-brightness", 2); bindRange("cl-contrast", 2); bindRange("cl-gamma", 2);
  bindRange("cl-shadows", 2); bindRange("cl-highlights", 2); bindRange("cl-histeq", 2); bindRange("cl-clahe", 2);
  bindRange("cl-wb", 2); bindRange("cl-sat", 2); bindRange("od-denoise", 2);
  bindRange("rs-quality", 0); bindRange("dm-radius", 1); bindRange("dm-noise", 3); bindRange("dm-reg", 3);

  // Tool tab switching + initial route tab
  for (const b of $$(".rtool-tab")) b.addEventListener("click", () => setToolTab(b.dataset.tool));
  setToolTab(root.dataset.initialTool || "clarity");

  // Dynamic conditional control visibility
  const syncDeblur = () => {
    const bt = $("#db-blur-type").value;
    $("#db-gauss-fields").hidden = bt !== "gaussian";
    $("#db-motion-fields").hidden = bt !== "motion";
    $("#db-iter-field").hidden = $("#db-method").value !== "richardson_lucy";
  };
  $("#db-blur-type").addEventListener("change", syncDeblur);
  $("#db-method").addEventListener("change", syncDeblur);
  syncDeblur();

  $("#up-scale").addEventListener("change", () => { $("#up-custom-fields").hidden = $("#up-scale").value !== "custom"; });
  const syncOldDoc = () => {
    const doc = $("#od-mode").value === "document";
    $("#od-old-opts").hidden = doc;
    $("#od-doc-opts").hidden = !doc;
  };
  $("#od-mode").addEventListener("change", syncOldDoc);
  $("#od-persp-on").addEventListener("change", () => { $("#od-corners").hidden = !$("#od-persp-on").checked; });
  $("#rs-format").addEventListener("change", () => { $("#rs-quality-wrap").hidden = $("#rs-format").value === "png"; });

  // Apply & Chain buttons
  $("#cl-clarity-run").addEventListener("click", async () => {
    const step = getClarityStep();
    if (!ensureSource()) return;
    setBusy(true, step.mode === "ai" ? "Running local ONNX AI + blind Wiener…" : `Restoring clarity (${step.mode})…`);
    try {
      const resp = await imageStudioRequest("/api/restore/clarity", buildFormData({ mode: step.mode }));
      pushUndo(`Restore Clarity (${step.mode})`);
      state.currentResult = resp.data;
      renderStage();
      renderMetricsAndDownloads();
      for (const w of resp.warnings || []) toast(w, "warn", 7000);
      toast(`Restore Clarity (${step.mode}) complete (${resp.data.output_bytes_label}).`, "success");
      addHistory({
        algorithm: "image_restoration",
        label: `Clarity (${step.mode})`,
        input_dims: `${resp.data.dimensions.processed_input.width}×${resp.data.dimensions.processed_input.height}`,
        output_dims: `${resp.data.dimensions.output.width}×${resp.data.dimensions.output.height}`,
        params: { mode: step.mode, format: resp.data.output_format },
        metrics: {
          laplacian_before: resp.data.metrics_before.laplacian_variance,
          laplacian_after: resp.data.metrics_after.laplacian_variance,
          output_bytes: resp.data.output_bytes,
        },
        duration_s: resp.data.timing.total_seconds,
      });
      renderHistoryPanel($("#restore-history"), { filterAlgo: "image_restoration" });
    } catch (err) {
      toast(err?.message || "Restore Clarity failed.", "error");
    } finally {
      setBusy(false);
      syncUndoButtons();
    }
  });
  $("#cl-clarity-queue").addEventListener("click", () => queueStep(getClarityStep()));
  $("#db-apply").addEventListener("click", () => runPipeline([getDeblurStep()], { label: `Deblur (${$("#db-method").value})` }));
  $("#db-queue").addEventListener("click", () => queueStep(getDeblurStep()));
  $("#auto-run").addEventListener("click", () => runPipeline([], { auto: true, label: "Auto Enhance" }));
  $("#auto-analyze").addEventListener("click", runDiagnostics);
  $("#dn-apply").addEventListener("click", () => runPipeline([getDenoiseStep()], { label: `Denoise (${$("#dn-method").value})` }));
  $("#dn-queue").addEventListener("click", () => queueStep(getDenoiseStep()));
  $("#up-apply").addEventListener("click", () => runPipeline([getUpscaleStep()], { label: `Upscale (${$("#up-scale").value})` }));
  $("#up-queue").addEventListener("click", () => queueStep(getUpscaleStep()));
  $("#cl-apply").addEventListener("click", () => runPipeline([getColorStep()], { label: "Color & Light" }));
  $("#cl-queue").addEventListener("click", () => queueStep(getColorStep()));
  $("#cl-reset").addEventListener("click", () => {
    for (const [id, v] of [["cl-exposure", 0], ["cl-brightness", 0], ["cl-contrast", 1], ["cl-gamma", 1], ["cl-shadows", 0], ["cl-highlights", 0], ["cl-histeq", 0], ["cl-clahe", 0], ["cl-wb", 0], ["cl-sat", 1]]) {
      const el = $(`#${id}`); el.value = String(v); el.dispatchEvent(new Event("input"));
    }
  });
  $("#od-apply").addEventListener("click", () => runPipeline([getOldDocStep()], { label: $("#od-mode").value === "document" ? "Document cleanup" : "Old photo restore" }));
  $("#od-queue").addEventListener("click", () => queueStep(getOldDocStep()));
  $("#rs-pipe-clear").addEventListener("click", () => { state.pipeline = []; renderPipelineChips(); });
  $("#rs-pipe-run").addEventListener("click", () => { if (state.pipeline.length) runPipeline(state.pipeline, { label: `Pipeline (${state.pipeline.length} steps)` }); });

  // File upload, drag-drop, clipboard paste
  const fileIn = $("#rs-file-input");
  $("#rs-browse").addEventListener("click", () => fileIn.click());
  $("#rs-empty-browse").addEventListener("click", () => fileIn.click());
  fileIn.addEventListener("change", () => { if (fileIn.files?.[0]) loadFile(fileIn.files[0]); fileIn.value = ""; });

  const dropWrap = $("#rs-canvas-wrap");
  dropWrap.addEventListener("dragover", (e) => { e.preventDefault(); dropWrap.classList.add("is-drag"); });
  dropWrap.addEventListener("dragleave", () => dropWrap.classList.remove("is-drag"));
  dropWrap.addEventListener("drop", (e) => {
    e.preventDefault(); dropWrap.classList.remove("is-drag");
    const f = e.dataTransfer?.files?.[0];
    if (f) loadFile(f);
  });
  document.addEventListener("paste", (e) => {
    const items = [...(e.clipboardData?.items || [])];
    const imgItem = items.find((it) => it.type.startsWith("image/"));
    if (imgItem) {
      const f = imgItem.getAsFile();
      if (f) { loadFile(f); toast("Pasted image from clipboard.", "info"); }
    }
  });

  // View modes, zoom, fullscreen, undo/redo/reset
  for (const r of $$('input[name="rs-view"]')) r.addEventListener("change", () => { if (r.checked) { state.view = r.value; renderStage(); } });
  $("#rs-zoom-in").addEventListener("click", () => { state.zoom = Math.min(4, (state.zoom ?? 1) + 0.25); renderStage(); });
  $("#rs-zoom-out").addEventListener("click", () => { state.zoom = Math.max(0.25, (state.zoom ?? 1) - 0.25); renderStage(); });
  $("#rs-zoom-fit").addEventListener("click", () => { state.zoom = null; renderStage(); });
  $("#rs-zoom-100").addEventListener("click", () => { state.zoom = 1.0; renderStage(); });
  $("#rs-fullscreen").addEventListener("click", () => dropWrap.classList.toggle("is-fullscreen"));
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") dropWrap.classList.remove("is-fullscreen");
  });

  $("#rs-undo").addEventListener("click", () => {
    if (!state.undoStack.length) return;
    state.redoStack.push({ label: "Current", result: state.currentResult, pipeline: state.pipeline.map((s) => ({ ...s })) });
    const prev = state.undoStack.pop();
    state.currentResult = prev.result;
    state.pipeline = prev.pipeline;
    renderPipelineChips(); renderStage(); renderMetricsAndDownloads(); syncUndoButtons();
  });
  $("#rs-redo").addEventListener("click", () => {
    if (!state.redoStack.length) return;
    state.undoStack.push({ label: "Prev", result: state.currentResult, pipeline: state.pipeline.map((s) => ({ ...s })) });
    const next = state.redoStack.pop();
    state.currentResult = next.result;
    state.pipeline = next.pipeline;
    renderPipelineChips(); renderStage(); renderMetricsAndDownloads(); syncUndoButtons();
  });
  $("#rs-reset").addEventListener("click", () => {
    state.currentResult = null;
    state.pipeline = [];
    state.undoStack = [];
    state.redoStack = [];
    renderPipelineChips(); renderStage(); renderMetricsAndDownloads(); syncUndoButtons();
    toast("Reset to original image.", "info");
  });

  // Batch & Demo buttons
  $("#bt-run").addEventListener("click", runBatch);
  $("#bt-cancel").addEventListener("click", () => { if (state.batchAbort) state.batchAbort.abort(); });
  $("#bt-zip").addEventListener("click", async () => {
    if (!state.batchOk.length) return;
    try {
      const saved = await downloadClientZip(
        state.batchOk.map((x) => ({ filename: x.filename, dataUri: x.dataUri })),
        `DimenLab_Batch_${state.batchOk.length}Images.zip`
      );
      toast(`Saved ${saved}`, "success");
    } catch (err) { toast(err?.message || "ZIP creation failed.", "error"); }
  });
  $("#dm-run").addEventListener("click", runDemo);

  // Samples & capabilities
  try {
    const [sampResp, capResp] = await Promise.all([apiGet("/api/images/samples"), apiGet("/api/restore/capabilities")]);
    state.samples = sampResp.data.samples || [];
    const sel1 = $("#rs-sample-select");
    const sel2 = $("#dm-sample");
    clear(sel1); clear(sel2);
    for (const s of state.samples) {
      sel1.append(h("option", { value: s.id, text: s.label }));
      sel2.append(h("option", { value: s.id, text: s.label }));
    }
    const caps = capResp.data;
    if (caps?.limits?.max_batch_images) state.maxBatch = caps.limits.max_batch_images;
    const aiInfo = caps?.ai_restoration;
    const aiTag = $("#cl-ai-tag");
    const aiHint = $("#cl-ai-hint");
    if (aiTag) {
      if (aiInfo?.available) {
        aiTag.textContent = "ready";
        aiTag.className = "tag";
      } else {
        aiTag.textContent = "optional";
        const aiRadio = $('input[name="cl-mode"][value="ai"]');
        if (aiRadio) aiRadio.disabled = true;
        if (aiHint && aiInfo?.setup_hint) { aiHint.hidden = false; aiHint.textContent = aiInfo.setup_hint; }
      }
    }
    if (caps?.neural_super_resolution && !caps.neural_super_resolution.available) {
      $("#rs-neural-note").hidden = false;
      $("#rs-neural-note-text").textContent = caps.neural_super_resolution.note;
    }
  } catch { /* non-fatal */ }

  $("#rs-load-sample").addEventListener("click", () => loadSample($("#rs-sample-select").value));
  $("#rs-empty-sample").addEventListener("click", () => loadSample($("#rs-sample-select").value || state.samples[0]?.id));

  renderHistoryPanel($("#restore-history"), { filterAlgo: "image_restoration" });
  renderStage();
  renderMetricsAndDownloads();
}

init();
