/* Shared UI helpers + shell behaviour (theme, mobile navigation, toasts).
   SECURITY: never build DOM from strings. `h()` only ever sets textContent / attributes,
   so dataset names, CSV headers and labels cannot inject markup. */

import { downloadExport, openReport, ApiClientError } from "./api.js";

export const config = (() => {
  try { return JSON.parse(document.body.dataset.config || "{}"); } catch { return {}; }
})();

const SVG_NS = "http://www.w3.org/2000/svg";

// ----------------------------------------------------------------- DOM helpers
export function h(tag, props = {}, ...children) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(props || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") el.className = v;
    else if (k === "text") el.textContent = v;
    else if (k === "dataset") Object.assign(el.dataset, v);
    else if (k.startsWith("on") && typeof v === "function") el.addEventListener(k.slice(2).toLowerCase(), v);
    else el.setAttribute(k, v === true ? "" : String(v));
  }
  for (const c of children.flat(Infinity)) {
    if (c === null || c === undefined || c === false) continue;
    el.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  return el;
}

export function icon(name, cls = "") {
  const svg = document.createElementNS(SVG_NS, "svg");
  svg.setAttribute("class", `icon ${cls}`.trim());
  svg.setAttribute("aria-hidden", "true");
  svg.setAttribute("focusable", "false");
  const use = document.createElementNS(SVG_NS, "use");
  use.setAttribute("href", `#i-${name}`);
  svg.append(use);
  return svg;
}

export const $ = (sel, root = document) => root.querySelector(sel);
export const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];
export const clear = (el) => { el.replaceChildren(); return el; };
export const debounce = (fn, ms = 200) => { let t; return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); }; };

// ------------------------------------------------------------------ formatting
export const fmt = {
  int: (n) => (n === null || n === undefined ? "N/A" : Number(n).toLocaleString("en-US")),
  num: (n, d = 3) => (n === null || n === undefined || !Number.isFinite(Number(n)) ? "N/A" : Number(n).toFixed(d)),
  pct: (ratio, d = 1) => (ratio === null || ratio === undefined ? "N/A" : `${(Number(ratio) * 100).toFixed(d)}%`),
  pctValue: (v, d = 2) => (v === null || v === undefined ? "N/A" : `${Number(v).toFixed(d)}%`),
  mse: (v) => (v === null || v === undefined ? "N/A" : Number(v).toFixed(6)),
  sec: (s) => (s === null || s === undefined ? "N/A" : s < 1 ? `${Math.round(s * 1000)} ms` : s < 10 ? `${s.toFixed(2)} s` : `${s.toFixed(1)} s`),
  date: (iso) => { const d = new Date(iso); return Number.isNaN(d.getTime()) ? "unknown date" : d.toLocaleDateString("en-GB", { year: "numeric", month: "short", day: "numeric" }); },
};

export function esc(s) { // for strings handed to Plotly text templates
  return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

// ---------------------------------------------------------------------- toasts
export function toast(message, kind = "info", ms) {
  const host = $("#toasts");
  if (!host) return;
  while (host.children.length >= 4) host.firstElementChild.remove();
  const iconName = kind === "success" ? "check" : kind === "info" ? "info" : "alert";
  const close = h("button", { type: "button", "aria-label": "Dismiss notification" }, icon("x"));
  const el = h("div", { class: `toast ${kind}`, role: kind === "error" ? "alert" : "status" }, icon(iconName), h("div", { text: message }), close);
  const remove = () => el.remove();
  close.addEventListener("click", remove);
  host.append(el);
  setTimeout(remove, ms ?? (kind === "error" ? 9000 : kind === "warn" ? 7000 : 4000));
}

// ------------------------------------------------------------- result widgets
export function badge(kind, text) { return h("span", { class: `badge ${kind}`, text }); }

export function infoButton(text) {
  return h("button", { type: "button", class: "info-btn", title: text, "aria-label": `About this metric: ${text}`, onclick: () => toast(text, "info", 9000) }, icon("help"));
}

/** items: [{label, value, unit, note, info, na}] */
export function kpiStrip(container, items) {
  const dl = h("dl", { class: "kpis" });
  for (const it of items) {
    dl.append(h("div", { class: `kpi${it.na ? " na" : ""}` },
      h("dt", {}, it.label, it.info ? infoButton(it.info) : null),
      h("dd", {}, it.value, it.unit ? h("span", { class: "unit", text: it.unit }) : null),
      it.note ? h("div", { class: "note", text: it.note }) : null));
  }
  clear(container).append(dl);
  return dl;
}

/** Provenance bar: always says whether numbers were computed live or precomputed offline. */
export function resultBar(container, result, meta = {}) {
  const pre = result.mode === "precomputed";
  const prov = result.provenance;
  let text;
  if (pre) {
    text = `Precomputed offline${prov ? ` on ${fmt.date(prov.generated_utc)} (${prov.hardware?.platform?.split("-")[0] || "developer machine"}, scikit-learn ${prov.libraries?.["scikit-learn"] || ""})` : ""}. `
      + "These are real results from the same code, but they were not computed when you opened this page.";
  } else {
    const t = result.timing?.total_seconds;
    text = `Computed just now on the server${t !== undefined ? ` in ${fmt.sec(t)}` : ""}.`;
    if (meta.cache_hit) text = "Served from the server's cache of an identical earlier run (built-in dataset, same parameters). " + text.replace("Computed just now", "Originally computed");
    if (meta.custom_dataset) text += " Your uploaded file was processed in memory and not stored.";
  }
  clear(container).append(h("div", { class: "resultbar" },
    badge(pre ? "pre" : "live", pre ? "Precomputed demo" : "Live result"),
    h("div", { class: "prov", text })));
}

export function table(columns, rows, { rightFrom = 1, wrap = false } = {}) {
  const head = h("tr", {}, columns.map((c, i) => h("th", { class: `${i >= rightFrom ? "r" : ""}${wrap ? " wrap" : ""}`.trim(), scope: "col", text: c })));
  const body = rows.map((r) => h("tr", {}, r.map((cell, i) => {
    const isNa = cell === "N/A";
    return h("td", { class: `${i >= rightFrom ? "r" : ""}${isNa ? " na" : ""}${wrap ? " wrap" : ""}`.trim() }, cell === null || cell === undefined ? "N/A" : cell);
  })));
  return h("div", { class: "tablewrap" }, h("table", { class: "table" }, h("thead", {}, head), h("tbody", {}, body)));
}

export function kvList(pairs) {
  const dl = h("dl", { class: "kv" });
  for (const [k, v] of pairs) dl.append(h("dt", { text: k }), h("dd", {}, v === null || v === undefined ? "N/A" : v));
  return dl;
}

export function emptyState(iconName, title, text, action) {
  return h("div", { class: "empty" }, icon(iconName), h("h3", { text: title }), h("p", { text }), action || null);
}

export function errorNotice(err, { onRetry } = {}) {
  const e = err instanceof ApiClientError ? err : new ApiClientError(err?.message || "Unexpected error");
  const hints = {
    busy: "Only one heavy analysis runs at a time on this server. Wait a few seconds and run it again.",
    rate_limited: "You are sending requests faster than the server allows.",
    umap_not_installed: "UMAP is an optional dependency; the rest of the app works without it.",
  };
  return h("div", { class: "notice error", role: "alert" }, icon("alert"), h("div", {},
    h("p", {}, h("strong", { text: "Could not complete that. " }), e.message),
    hints[e.code] ? h("p", { class: "small", text: hints[e.code] }) : null,
    e.field ? h("p", { class: "small", text: e.field === "file" ? "Check the file you chose." : `Check the "${e.field}" setting.` }) : null,
    onRetry ? h("button", { type: "button", class: "btn btn-sm", onclick: onRetry }, icon("reset"), "Try again") : null));
}

const EXPORT_LABELS = {
  pca_full_csv: "Full reduced dataset (CSV)",
  embedding_csv: "2D/3D plot coordinates (CSV)", variance_csv: "Explained variance (CSV)", config_json: "Experiment config (JSON)",
  metrics_json: "Metrics (JSON)", metrics_csv: "Metrics (CSV)", report: "Printable report",
};

/** Download buttons for a result. `getResult` is called at click time so it always exports what is on screen. */
export function exportBar(container, getResult, kinds = ["embedding_csv", "variance_csv", "config_json", "metrics_json", "metrics_csv", "report"], customHandlers = {}) {
  const row = h("div", { class: "btn-row" });
  for (const kind of kinds) {
    const label = customHandlers[kind]?.label || EXPORT_LABELS[kind] || kind;
    row.append(h("button", {
      type: "button", class: "btn btn-sm",
      onclick: async (ev) => {
        const btn = ev.currentTarget;
        const result = getResult();
        if (!result) return toast("Nothing to export yet. Run an analysis first.", "warn");
        btn.disabled = true;
        try {
          if (customHandlers[kind]?.run) {
            const name = await customHandlers[kind].run(result);
            if (name) toast(`Saved ${name}`, "success");
          } else if (kind === "report") { openReport(result); toast("Report opened in a new tab. Use Print there to save as PDF.", "success"); }
          else { const name = await downloadExport(kind, result); toast(`Saved ${name}`, "success"); }
        } catch (err) { toast(err.message, "error"); } finally { btn.disabled = false; }
      },
    }, icon(kind === "report" ? "printer" : "download"), label));
  }
  // Universal chart snapshot & Download All (ZIP) actions on every lab export bar
  const firstChart = () => [...document.querySelectorAll(".js-plotly-plot")].find((el) => el.offsetParent !== null && el.data);
  row.append(h("button", {
    type: "button", class: "btn btn-sm",
    onclick: async (ev) => {
      const ch = firstChart();
      if (!ch) return toast("No rendered chart found on screen yet.", "warn");
      const btn = ev.currentTarget; btn.disabled = true;
      try {
        const dl = await import("./downloads.js");
        const uri = await dl.exportChartPngDataUri(ch, 1280, 720);
        const algo = (getResult()?.algorithm || "chart").replace(/[^a-z0-9_-]/gi, "_");
        dl.downloadDataUri(uri, dl.buildFilename(algo, "Chart", "1280x720", "png"));
        toast("Saved chart PNG snapshot.", "success");
      } catch (err) { toast(err.message, "error"); } finally { btn.disabled = false; }
    },
  }, icon("image"), "Chart PNG"));
  row.append(h("button", {
    type: "button", class: "btn btn-sm",
    onclick: async (ev) => {
      const ch = firstChart();
      if (!ch) return toast("No rendered chart found on screen yet.", "warn");
      const btn = ev.currentTarget; btn.disabled = true;
      try {
        const dl = await import("./downloads.js");
        const algo = (getResult()?.algorithm || "DimenLab").replace(/[^a-z0-9_-]/gi, "_");
        const html = await dl.buildStandaloneChartHtml(ch, `DimenLab — ${algo}`);
        dl.downloadText(html, dl.buildFilename(algo, "Chart", "offline", "html"), "text/html;charset=utf-8");
        toast("Saved offline standalone HTML chart.", "success");
      } catch (err) { toast(err.message, "error"); } finally { btn.disabled = false; }
    },
  }, icon("file"), "Chart HTML"));
  row.append(h("button", {
    type: "button", class: "btn btn-sm btn-accent",
    onclick: async (ev) => {
      const result = getResult();
      if (!result) return toast("Nothing to package yet. Run an analysis first.", "warn");
      const btn = ev.currentTarget; btn.disabled = true;
      try {
        const dl = await import("./downloads.js");
        const algo = String(result.algorithm || "Experiment").replace(/[^a-z0-9_-]/gi, "_");
        const entries = [{ filename: `${algo}_result.json`, text: JSON.stringify({ ...result, images: undefined }, null, 2) }];
        if (result.images?.reconstruction_download_png || result.images?.reconstruction) {
          entries.push({ filename: dl.buildFilename(algo, "Reconstruction", "", "png"), dataUri: result.images.reconstruction_download_png || result.images.reconstruction });
        }
        if (result.images?.error_heatmap) {
          entries.push({ filename: dl.buildFilename(algo, "ErrorHeatmap", "", "png"), dataUri: result.images.error_heatmap });
        }
        const ch = firstChart();
        if (ch) {
          try {
            entries.push({ filename: `${algo}_chart.png`, dataUri: await dl.exportChartPngDataUri(ch, 1280, 720) });
          } catch { /* chart export optional */ }
        }
        const saved = await dl.downloadClientZip(entries, `DimenLab_${algo}_All_Results.zip`);
        toast(`Saved ${saved} (${entries.length} files)`, "success");
      } catch (err) { toast(err.message, "error"); } finally { btn.disabled = false; }
    },
  }, icon("archive"), "Download All (ZIP)"));

  clear(container).append(h("section", { class: "panel" },
    h("div", { class: "panel-head" }, h("h2", { text: "Export this result" }),
      h("span", { class: "sub", text: "Files include row ids, labels, parameters, seed, timing and whether the result was live or precomputed." })),
    h("div", { class: "panel-body" }, row)));
}

/** Accessible tabs: <div role=tablist> buttons[role=tab][aria-controls] + panels[role=tabpanel]. */
export function initTabs(root, onChange) {
  const tabs = $$('[role="tab"]', root);
  const select = (tab, focus = false) => {
    for (const t of tabs) {
      const on = t === tab;
      t.setAttribute("aria-selected", String(on));
      t.tabIndex = on ? 0 : -1;
      const panel = document.getElementById(t.getAttribute("aria-controls"));
      if (panel) panel.hidden = !on;
    }
    if (focus) tab.focus();
    if (onChange) onChange(tab.getAttribute("aria-controls"));
  };
  tabs.forEach((t, i) => {
    t.addEventListener("click", () => select(t));
    t.addEventListener("keydown", (e) => {
      const dir = e.key === "ArrowRight" ? 1 : e.key === "ArrowLeft" ? -1 : 0;
      if (e.key === "Home") { e.preventDefault(); select(tabs[0], true); }
      else if (e.key === "End") { e.preventDefault(); select(tabs[tabs.length - 1], true); }
      else if (dir) { e.preventDefault(); select(tabs[(i + dir + tabs.length) % tabs.length], true); }
    });
  });
  const initial = tabs.find((t) => t.getAttribute("aria-selected") === "true") || tabs[0];
  if (initial) select(initial);
  return { select: (id) => { const t = tabs.find((x) => x.getAttribute("aria-controls") === id); if (t) select(t); } };
}

// ------------------------------------------------------------------- app shell
function initShell() {
  const root = document.documentElement;
  const toggle = $("#theme-toggle");
  const syncTheme = () => {
    const light = root.dataset.theme === "light";
    if (!toggle) return;
    toggle.setAttribute("aria-pressed", String(light));
    toggle.setAttribute("aria-label", light ? "Switch to dark theme" : "Switch to light theme");
    $(".when-dark", toggle).hidden = light;
    $(".when-light", toggle).hidden = !light;
  };
  syncTheme();
  toggle?.addEventListener("click", () => {
    const next = root.dataset.theme === "light" ? "dark" : "light";
    root.dataset.theme = next;
    try { localStorage.setItem("dimenlab-theme", next); } catch { /* storage unavailable */ }
    syncTheme();
    document.dispatchEvent(new CustomEvent("dimenlab:theme", { detail: next }));
  });

  const sidebar = $("#sidebar"), btn = $("#nav-toggle"), closeBtn = $("#nav-close"), scrim = $("#scrim");
  const setOpen = (open) => {
    sidebar.classList.toggle("open", open);
    scrim.hidden = !open;
    btn.setAttribute("aria-expanded", String(open));
    btn.setAttribute("aria-label", open ? "Close navigation" : "Open navigation");
  };
  btn?.addEventListener("click", () => setOpen(!sidebar.classList.contains("open")));
  closeBtn?.addEventListener("click", () => { setOpen(false); btn?.focus(); });
  scrim?.addEventListener("click", () => { setOpen(false); btn?.focus(); });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape" && sidebar.classList.contains("open")) { setOpen(false); btn?.focus(); } });
  $$(".nav a").forEach((a) => a.addEventListener("click", () => setOpen(false)));
  window.matchMedia("(min-width: 901px)").addEventListener("change", (m) => { if (m.matches) setOpen(false); });
}

initShell();
window.addEventListener("unhandledrejection", (e) => {
  if (e.reason instanceof ApiClientError) return; // pages show these themselves
  console.error(e.reason);
  toast("Something unexpected went wrong in the page. Reload and try again.", "error");
});
