/* Universal Download System for DimenLab v3.0.0.
   Supports PNG/JPEG/WebP, CSV, JSON, NPZ, side-by-side comparison PNG canvas composition,
   standalone HTML chart exports, server-safe ZIP, AND a pure-JS zero-dependency CRC32
   client-side ZIP builder so Batch Processing and "Download All Results" work instantaneously
   without re-uploading files to the server. */

import { clear, h, icon, toast } from "./app.js";
import { dataUriToBlob, saveBlob } from "./api.js";

// ------------------------------------------------------------------ naming & primitives
export function cleanFilename(name, fallback = "DimenLab_Output") {
  const s = String(name || fallback).replace(/[^a-zA-Z0-9._-]+/g, "_").replace(/^_+|_+$/g, "");
  return s.slice(0, 110) || fallback;
}

export function buildFilename(op, params = "", dims = "", ext = "png") {
  const parts = ["DimenLab", op];
  if (params) parts.push(params);
  if (dims) parts.push(dims);
  return cleanFilename(parts.join("_")) + "." + String(ext).replace(/^\./, "").toLowerCase();
}

export function downloadDataUri(uri, filename) {
  if (!uri) throw new Error("No generated output available to download.");
  saveBlob(dataUriToBlob(uri), cleanFilename(filename));
}

export function downloadText(content, filename, mime = "text/plain;charset=utf-8") {
  saveBlob(new Blob([String(content)], { type: mime }), cleanFilename(filename));
}

export function downloadJson(obj, filename) {
  downloadText(JSON.stringify(obj, null, 2), filename, "application/json;charset=utf-8");
}

export function safeCsvString(headers, rows) {
  const escCell = (v) => {
    let s = v === null || v === undefined ? "" : String(v);
    if (/^[=+\-@\t\r]/.test(s)) s = "'" + s;
    if (/[",\r\n]/.test(s)) return '"' + s.replace(/"/g, '""') + '"';
    return s;
  };
  return [headers.map(escCell).join(","), ...rows.map((r) => r.map(escCell).join(","))].join("\n");
}

export function downloadCsv(headers, rows, filename) {
  downloadText(safeCsvString(headers, rows), filename, "text/csv;charset=utf-8");
}

// ------------------------------------------------------------------ pure-JS client ZIP (CRC32 + STORE)
const CRC_TABLE = (() => {
  const t = new Uint32Array(256);
  for (let i = 0; i < 256; i++) {
    let c = i;
    for (let k = 0; k < 8; k++) c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
    t[i] = c >>> 0;
  }
  return t;
})();

function crc32(bytes) {
  let c = 0xffffffff;
  for (let i = 0; i < bytes.length; i++) c = CRC_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}

const encoder = new TextEncoder();

async function toBytes(item) {
  if (item.bytes instanceof Uint8Array) return item.bytes;
  if (item.blob instanceof Blob) return new Uint8Array(await item.blob.arrayBuffer());
  if (typeof item.dataUri === "string") return new Uint8Array(await dataUriToBlob(item.dataUri).arrayBuffer());
  if (typeof item.text === "string") return encoder.encode(item.text);
  throw new Error(`Unsupported ZIP entry for ${item.filename}`);
}

/** Build a valid ZIP Blob entirely in the browser (works desktop & mobile, zero server overhead). */
export async function buildClientZip(entries) {
  if (!entries || !entries.length) throw new Error("No files available to package.");
  const used = new Set();
  const localParts = [];
  const centralParts = [];
  let offset = 0;

  for (let i = 0; i < entries.length; i++) {
    const rawName = cleanFilename(entries[i].filename || `file_${i + 1}.bin`);
    let name = rawName;
    let n = 2;
    while (used.has(name.toLowerCase())) {
      const dot = rawName.lastIndexOf(".");
      name = dot > 0 ? `${rawName.slice(0, dot)}_${n}${rawName.slice(dot)}` : `${rawName}_${n}`;
      n++;
    }
    used.add(name.toLowerCase());

    const data = await toBytes(entries[i]);
    const nameBytes = encoder.encode(name);
    const crc = crc32(data);

    // Local file header (30 + nameLen)
    const lh = new ArrayBuffer(30 + nameBytes.length);
    const lv = new DataView(lh);
    lv.setUint32(0, 0x04034b50, true);
    lv.setUint16(4, 20, true);
    lv.setUint16(6, 0x0800, true); // UTF-8
    lv.setUint16(8, 0, true);      // STORE (fast, avoids double-compressing PNG/JPG/WebP)
    lv.setUint16(10, 0, true);
    lv.setUint16(12, 0x5521, true);
    lv.setUint32(14, crc, true);
    lv.setUint32(18, data.length, true);
    lv.setUint32(22, data.length, true);
    lv.setUint16(26, nameBytes.length, true);
    lv.setUint16(28, 0, true);
    new Uint8Array(lh, 30).set(nameBytes);

    localParts.push(new Uint8Array(lh), data);

    // Central directory header (46 + nameLen)
    const ch = new ArrayBuffer(46 + nameBytes.length);
    const cv = new DataView(ch);
    cv.setUint32(0, 0x02014b50, true);
    cv.setUint16(4, 20, true);
    cv.setUint16(6, 20, true);
    cv.setUint16(8, 0x0800, true);
    cv.setUint16(10, 0, true);
    cv.setUint16(12, 0, true);
    cv.setUint16(14, 0x5521, true);
    cv.setUint32(16, crc, true);
    cv.setUint32(20, data.length, true);
    cv.setUint32(24, data.length, true);
    cv.setUint16(28, nameBytes.length, true);
    cv.setUint16(30, 0, true);
    cv.setUint16(32, 0, true);
    cv.setUint16(34, 0, true);
    cv.setUint16(36, 0, true);
    cv.setUint32(38, 0, true);
    cv.setUint32(42, offset, true);
    new Uint8Array(ch, 46).set(nameBytes);
    centralParts.push(new Uint8Array(ch));

    offset += 30 + nameBytes.length + data.length;
  }

  let centralSize = 0;
  for (const p of centralParts) centralSize += p.length;
  const eocd = new ArrayBuffer(22);
  const ev = new DataView(eocd);
  ev.setUint32(0, 0x06054b50, true);
  ev.setUint16(4, 0, true);
  ev.setUint16(6, 0, true);
  ev.setUint16(8, entries.length, true);
  ev.setUint16(10, entries.length, true);
  ev.setUint32(12, centralSize, true);
  ev.setUint32(16, offset, true);
  ev.setUint16(20, 0, true);

  return new Blob([...localParts, ...centralParts, new Uint8Array(eocd)], { type: "application/zip" });
}

export async function downloadClientZip(entries, zipName = "DimenLab_All_Results.zip") {
  const blob = await buildClientZip(entries);
  const name = cleanFilename(zipName.endsWith(".zip") ? zipName : `${zipName}.zip`);
  saveBlob(blob, name);
  return name;
}

// ------------------------------------------------------------------ comparison canvas PNG
function loadImg(src) {
  return new Promise((resolve, reject) => {
    const im = new Image();
    im.onload = () => resolve(im);
    im.onerror = () => reject(new Error("Could not load image for comparison sheet."));
    im.src = src;
  });
}

/** Compose side-by-side Original vs Processed PNG in memory (never uploaded to server). */
export async function buildComparisonPngDataUri(leftUri, rightUri, leftLabel = "Original", rightLabel = "Processed") {
  const [imL, imR] = await Promise.all([loadImg(leftUri), loadImg(rightUri)]);
  const maxH = Math.min(1200, Math.max(imL.naturalHeight, imR.naturalHeight));
  const wL = Math.round(imL.naturalWidth * (maxH / imL.naturalHeight));
  const wR = Math.round(imR.naturalWidth * (maxH / imR.naturalHeight));
  const pad = 16;
  const header = 34;
  const c = document.createElement("canvas");
  c.width = wL + wR + pad * 3;
  c.height = maxH + header + pad * 2;
  const ctx = c.getContext("2d");
  ctx.fillStyle = "#f8fafc";
  ctx.fillRect(0, 0, c.width, c.height);
  ctx.fillStyle = "#0f172a";
  ctx.font = "600 14px system-ui, -apple-system, sans-serif";
  ctx.fillText(leftLabel, pad, 24);
  ctx.fillText(rightLabel, pad * 2 + wL, 24);
  ctx.drawImage(imL, pad, header + 4, wL, maxH);
  ctx.drawImage(imR, pad * 2 + wL, header + 4, wR, maxH);
  return c.toDataURL("image/png");
}

// ------------------------------------------------------------------ chart PNG / standalone HTML
export async function exportChartPngDataUri(chartEl, width = 1200, height = 720) {
  if (!window.Plotly || !chartEl || !chartEl.data) throw new Error("Chart is not rendered yet.");
  return window.Plotly.toImage(chartEl, { format: "png", width, height, scale: 2 });
}

export async function buildStandaloneChartHtml(chartEl, title = "DimenLab Chart") {
  const imgUri = await exportChartPngDataUri(chartEl, 1280, 720);
  const esc = (s) => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  const safeJson = JSON.stringify({ data: chartEl.data || [], layout: chartEl.layout || {} }, null, 2).replace(/</g, "\\u003c");
  return `<!doctype html><html lang="en"><head><meta charset="utf-8"><title>${esc(title)}</title>`
    + `<style>body{font-family:system-ui,-apple-system,sans-serif;max-width:1100px;margin:2rem auto;padding:0 1rem;color:#0f172a;background:#f8fafc}`
    + `img{max-width:100%;border:1px solid #e2e8f0;border-radius:10px;background:#fff}pre{background:#fff;border:1px solid #e2e8f0;border-radius:8px;padding:1rem;overflow:auto;max-height:360px;font-size:12px}</style></head>`
    + `<body><h1>${esc(title)}</h1><p>Self-contained offline snapshot exported from DimenLab (no external CDN scripts).</p>`
    + `<img src="${imgUri}" alt="${esc(title)}"><h2>Underlying Chart Data (JSON)</h2><pre>${esc(safeJson)}</pre></body></html>`;
}

// ------------------------------------------------------------------ reusable download bar
/** Render individual download buttons + a "Download All (ZIP)" button.
 *  items: [{ label, filename, get: async () => ({ dataUri?, text?, blob? }), iconName?, primary? }] */
export function renderDownloadBar(container, items, { title = "Downloads", subtitle = "Exact final outputs — never screenshots or thumbnails", zipName = "DimenLab_All_Results.zip" } = {}) {
  if (!container) return;
  const valid = (items || []).filter(Boolean);
  if (!valid.length) { clear(container); return; }

  const btns = valid.map((it) => h("button", {
    type: "button",
    class: `btn btn-sm${it.primary ? " btn-primary" : ""}`,
    onclick: async (ev) => {
      const btn = ev.currentTarget;
      btn.disabled = true;
      try {
        const payload = await it.get();
        if (payload.dataUri) downloadDataUri(payload.dataUri, it.filename);
        else if (payload.blob) saveBlob(payload.blob, cleanFilename(it.filename));
        else if (typeof payload.text === "string") downloadText(payload.text, it.filename, payload.mime || "text/plain;charset=utf-8");
        toast(`Saved ${cleanFilename(it.filename)}`, "success");
      } catch (err) {
        toast(err?.message || "Download failed.", "error");
      } finally {
        btn.disabled = false;
      }
    },
  }, icon(it.iconName || "download"), it.label));

  if (valid.length >= 2) {
    btns.push(h("button", {
      type: "button",
      class: "btn btn-sm btn-accent",
      onclick: async (ev) => {
        const btn = ev.currentTarget;
        btn.disabled = true;
        try {
          const entries = [];
          for (const it of valid) {
            try {
              const p = await it.get();
              entries.push({ filename: it.filename, ...p });
            } catch { /* skip optional item that isn't ready */ }
          }
          if (!entries.length) throw new Error("Nothing available to package.");
          const saved = await downloadClientZip(entries, zipName);
          toast(`Saved ${saved} (${entries.length} files)`, "success");
        } catch (err) {
          toast(err?.message || "Could not create ZIP.", "error");
        } finally {
          btn.disabled = false;
        }
      },
    }, icon("archive"), `Download All (${valid.length} files, ZIP)`));
  }

  clear(container).append(h("section", { class: "panel", "aria-label": title },
    h("div", { class: "panel-head" }, h("h2", { text: title }), subtitle ? h("span", { class: "sub", text: subtitle }) : null),
    h("div", { class: "panel-body" }, h("div", { class: "btn-row" }, ...btns))));
}
