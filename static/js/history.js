/* Browser-local, metadata-only experiment history & deterministic interpretation card.
   PRIVACY INVARIANT: Never stores uploaded photographs, filenames, CSV contents,
   reconstructed image bytes, or personal data — strict allowlist of scalar metadata only. */

import { clear, fmt, h, icon, toast } from "./app.js";
import { saveBlob } from "./api.js";

const STORAGE_KEY = "dimenlab-history-v1";
const MAX_ENTRIES = 25;

const ALLOWED_KEYS = new Set([
  "id", "timestamp", "algorithm", "label", "input_dims", "output_dims",
  "params", "metrics", "duration_s",
]);

function safeScalarMap(obj, maxKeys = 16) {
  if (!obj || typeof obj !== "object") return {};
  const out = {};
  let count = 0;
  for (const [k, v] of Object.entries(obj)) {
    if (count >= maxKeys) break;
    const key = String(k).slice(0, 48);
    if (/file|name|uri|image|data|csv|bytes|pixel|base64/i.test(key)) continue;
    if (v === null || typeof v === "boolean" || (typeof v === "number" && Number.isFinite(v))) {
      out[key] = v;
      count += 1;
    } else if (typeof v === "string") {
      out[key] = v.slice(0, 80);
      count += 1;
    }
  }
  return out;
}

function sanitizeEntry(raw) {
  if (!raw || typeof raw !== "object") return null;
  const entry = {
    id: String(raw.id || `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 7)}`).slice(0, 40),
    timestamp: String(raw.timestamp || new Date().toISOString()).slice(0, 32),
    algorithm: String(raw.algorithm || "experiment").slice(0, 40),
    label: String(raw.label || "Experiment").slice(0, 90),
    input_dims: String(raw.input_dims || "—").slice(0, 60),
    output_dims: String(raw.output_dims || "—").slice(0, 60),
    params: safeScalarMap(raw.params, 14),
    metrics: safeScalarMap(raw.metrics, 14),
    duration_s: typeof raw.duration_s === "number" && Number.isFinite(raw.duration_s) ? Number(raw.duration_s.toFixed(4)) : null,
  };
  return Object.fromEntries(Object.entries(entry).filter(([k]) => ALLOWED_KEYS.has(k)));
}

export function listHistory(filterAlgo = null) {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    const arr = raw ? JSON.parse(raw) : [];
    if (!Array.isArray(arr)) return [];
    const clean = arr.map(sanitizeEntry).filter(Boolean);
    return filterAlgo ? clean.filter((e) => e.algorithm === filterAlgo) : clean;
  } catch {
    return [];
  }
}

export function addHistory(entry) {
  const clean = sanitizeEntry(entry);
  if (!clean) return null;
  try {
    const items = [clean, ...listHistory()].slice(0, MAX_ENTRIES);
    localStorage.setItem(STORAGE_KEY, JSON.stringify(items));
    return clean;
  } catch {
    return null;
  }
}

export function deleteHistory(id) {
  try {
    const items = listHistory().filter((e) => e.id !== id);
    localStorage.setItem(STORAGE_KEY, JSON.stringify(items));
  } catch { /* ignore storage errors */ }
}

export function clearHistory() {
  try {
    localStorage.removeItem(STORAGE_KEY);
  } catch { /* ignore */ }
}

function safeCsvCell(v) {
  let s = v === null || v === undefined ? "" : String(v);
  if (/^[=+\-@\t\r]/.test(s)) s = "'" + s;
  if (/[",\r\n]/.test(s)) return '"' + s.replace(/"/g, '""') + '"';
  return s;
}

export function exportHistoryJson(filterAlgo = null) {
  const items = listHistory(filterAlgo);
  saveBlob(new Blob([JSON.stringify({ app: "DimenLab", privacy: "metadata-only (no images, filenames, or CSV contents)", entries: items }, null, 2)], { type: "application/json" }), "dimenlab_experiment_history.json");
}

export function exportHistoryCsv(filterAlgo = null) {
  const items = listHistory(filterAlgo);
  const header = ["timestamp", "algorithm", "label", "input_dims", "output_dims", "duration_s", "params_json", "metrics_json"];
  const lines = [header.join(",")];
  for (const e of items) {
    lines.push([e.timestamp, e.algorithm, e.label, e.input_dims, e.output_dims, e.duration_s ?? "", JSON.stringify(e.params), JSON.stringify(e.metrics)].map(safeCsvCell).join(","));
  }
  saveBlob(new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8" }), "dimenlab_experiment_history.csv");
}

/** Deterministic result interpretation panel with expandable technical interview explanation. */
export function renderInterpretation(target, interp) {
  if (!target) return;
  clear(target);
  if (!interp || !interp.headline) {
    target.hidden = true;
    return;
  }
  target.hidden = false;
  const pts = Array.isArray(interp.points) ? interp.points : [];
  target.append(
    h("div", { class: "panel interp-panel" },
      h("div", { class: "panel-head" },
        h("h2", {}, icon("info"), "Result interpretation"),
        h("span", { class: "sub", text: "deterministic rules · no external AI" })),
      h("div", { class: "panel-body stack", style: "gap:12px" },
        h("p", { class: "interp-headline" }, h("strong", { text: interp.headline })),
        pts.length
          ? h("ul", { class: "list-tight small" }, ...pts.map((p) => h("li", {}, h("strong", { text: `${p.topic}: ` }), p.text)))
          : null,
        interp.next_step
          ? h("div", { class: "interp-next small" }, h("strong", { text: "Try next: " }), interp.next_step)
          : null,
        interp.technical_explanation
          ? h("details", { class: "interp-tech" },
              h("summary", { text: "Technical / interview explanation" }),
              h("p", { class: "small muted", text: interp.technical_explanation }))
          : null)));
}

/** Render interactive localStorage experiment history table with compare / restore / delete / export. */
export function renderHistoryPanel(target, { filterAlgo = null, onRestore = null } = {}) {
  if (!target) return;
  let selected = new Set();

  function draw() {
    const items = listHistory(filterAlgo);
    clear(target);

    const compareBtn = h("button", {
      type: "button",
      class: "btn btn-sm",
      disabled: true,
      onclick: () => {
        const chosen = items.filter((it) => selected.has(it.id));
        if (chosen.length < 2) return;
        renderCompareBox(chosen);
      },
    }, "Compare selected");

    const compareSlot = h("div", { class: "history-compare", hidden: true });

    function renderCompareBox(chosen) {
      clear(compareSlot);
      const metricKeys = [...new Set(chosen.flatMap((c) => Object.keys(c.metrics || {})))].slice(0, 10);
      const thead = h("thead", {}, h("tr", {}, h("th", { text: "Field" }), ...chosen.map((c) => h("th", { class: "num", text: `${c.label.slice(0, 26)}` }))));
      const rows = [
        ["Input dims", ...chosen.map((c) => c.input_dims)],
        ["Output dims", ...chosen.map((c) => c.output_dims)],
        ["Duration", ...chosen.map((c) => (c.duration_s !== null ? fmt.sec(c.duration_s) : "N/A"))],
        ...metricKeys.map((k) => [k.replace(/_/g, " "), ...chosen.map((c) => formatMetric(c.metrics?.[k]))]),
      ];
      const tbody = h("tbody", {}, ...rows.map((r) => h("tr", {}, h("td", {}, h("strong", { text: r[0] })), ...r.slice(1).map((v) => h("td", { class: "num mono", text: String(v) })))));
      compareSlot.append(
        h("div", { class: "panel-head", style: "border-top:1px solid var(--border);margin-top:8px" },
          h("h3", { text: `Side-by-side comparison (${chosen.length} runs)` }),
          h("button", { type: "button", class: "btn btn-sm", onclick: () => { compareSlot.hidden = true; } }, "Close")),
        h("div", { class: "tablewrap" }, h("table", { class: "table" }, thead, tbody)));
      compareSlot.hidden = false;
    }

    const head = h("div", { class: "panel-head" },
      h("div", {},
        h("h2", { text: "Local experiment history" }),
        h("span", { class: "sub", text: `stored only in this browser (max ${MAX_ENTRIES} runs) · no images, filenames, or CSV contents saved` })),
      h("div", { class: "btn-row" },
        compareBtn,
        h("button", { type: "button", class: "btn btn-sm", disabled: !items.length, onclick: () => exportHistoryJson(filterAlgo) }, icon("download"), "JSON"),
        h("button", { type: "button", class: "btn btn-sm", disabled: !items.length, onclick: () => exportHistoryCsv(filterAlgo) }, icon("download"), "CSV"),
        h("button", {
          type: "button",
          class: "btn btn-sm",
          disabled: !items.length,
          onclick: () => { clearHistory(); selected.clear(); draw(); toast("Local experiment history cleared.", "info"); },
        }, "Clear all")));

    if (!items.length) {
      target.append(h("section", { class: "panel", "aria-label": "Local experiment history" },
        head,
        h("div", { class: "panel-body small muted", text: "Run an experiment above to record its numeric metadata here locally in your browser." })));
      return;
    }

    const tbody = h("tbody", {}, ...items.map((it) => {
      const cb = h("input", {
        type: "checkbox",
        "aria-label": `Select ${it.label} for comparison`,
        checked: selected.has(it.id),
        onchange: () => {
          if (cb.checked) {
            if (selected.size >= 4) { cb.checked = false; toast("Select up to 4 experiments to compare.", "warn"); return; }
            selected.add(it.id);
          } else {
            selected.delete(it.id);
          }
          compareBtn.disabled = selected.size < 2;
          compareBtn.textContent = selected.size >= 2 ? `Compare (${selected.size})` : "Compare selected";
        },
      });
      const metricSummary = Object.entries(it.metrics || {}).slice(0, 3).map(([k, v]) => `${k}: ${formatMetric(v)}`).join(" · ") || "—";
      const timeStr = it.timestamp.replace("T", " ").slice(0, 16);
      return h("tr", {},
        h("td", {}, cb),
        h("td", { class: "mono small faint", text: timeStr }),
        h("td", {}, h("strong", { text: it.label }), h("div", { class: "small faint mono", text: `${it.input_dims} → ${it.output_dims}` })),
        h("td", { class: "small mono", style: "white-space:normal;max-width:300px;word-break:break-word", text: metricSummary }),
        h("td", { class: "num mono small", text: it.duration_s !== null ? fmt.sec(it.duration_s) : "—" }),
        h("td", { class: "num" },
          h("div", { class: "btn-row", style: "justify-content:flex-end;gap:6px" },
            onRestore ? h("button", { type: "button", class: "btn btn-sm", onclick: () => onRestore(it) }, "Restore") : null,
            h("button", {
              type: "button", class: "btn btn-sm", "aria-label": `Delete ${it.label}`,
              onclick: () => { deleteHistory(it.id); selected.delete(it.id); draw(); },
            }, "Delete"))));
    }));

    const tableEl = h("div", { class: "tablewrap" },
      h("table", { class: "table" },
        h("thead", {}, h("tr", {},
          h("th", { text: "" }),
          h("th", { text: "UTC Time" }),
          h("th", { text: "Experiment & dims" }),
          h("th", { text: "Key metrics" }),
          h("th", { class: "num", text: "Time" }),
          h("th", { class: "num", text: "Actions" }))),
        tbody));

    target.append(h("section", { class: "panel", "aria-label": "Local experiment history" }, head, tableEl, compareSlot));
  }

  draw();
  return { refresh: draw };
}

function formatMetric(v) {
  if (v === null || v === undefined) return "N/A";
  if (typeof v === "boolean") return v ? "yes" : "no";
  if (typeof v === "number") {
    if (Math.abs(v) > 0 && Math.abs(v) < 0.001) return v.toExponential(2);
    return Number.isInteger(v) ? String(v) : v.toFixed(4);
  }
  return String(v);
}
