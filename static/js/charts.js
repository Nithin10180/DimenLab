/* Plotly wrappers. All colours come from CSS variables so light/dark and the validated class palette
   stay in one place (main.css). Every user-controlled string passed to Plotly goes through esc(). */

import { esc } from "./app.js";

const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

export function themeTokens() {
  return {
    text: css("--text"), text2: css("--text-2"), text3: css("--text-3"), grid: css("--grid"), axis: css("--axis"),
    panel: css("--panel"), panel2: css("--panel-2"), border: css("--border-strong"), accent: css("--accent"),
    violet: css("--violet"), teal: css("--teal"), danger: css("--danger"), font: css("--font"), mid: css("--div-mid") || "#383838",
  };
}

export const seriesColor = (i) => css(`--c${(i % 8) + 1}`);

/** Class colour: categorical slots 1-8 in fixed order; ordinal labels use the one-hue ramp. */
export function classColor(label, ordinal = false) {
  if (label === null || label === undefined || label < 0) return css("--c1");
  return ordinal ? css(`--ord${(label % 6) + 1}`) : css(`--c${(label % 8) + 1}`);
}

/* Ten classes exceed the 8 validated hues, so classes 9 and 10 reuse a hue but switch to a diamond marker
   (composite encoding). Cluster labels, legend filtering and hover names are the other identity channels. */
export const classSymbol = (label, ordinal = false) => (!ordinal && label >= 8 ? "diamond" : "circle");

function withAlpha(hex, a) {
  const m = /^#([0-9a-f]{6})$/i.exec(hex.trim());
  if (!m) return hex;
  const n = parseInt(m[1], 16);
  return `rgba(${(n >> 16) & 255},${(n >> 8) & 255},${n & 255},${a})`;
}

const median = (arr) => {
  const s = [...arr].sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
};

function deepMerge(a, b) {
  const out = { ...a };
  for (const [k, v] of Object.entries(b || {})) {
    out[k] = v && typeof v === "object" && !Array.isArray(v) && typeof a?.[k] === "object" && !Array.isArray(a?.[k]) ? deepMerge(a[k], v) : v;
  }
  return out;
}

export function baseLayout(t, extra = {}) {
  const axis = { gridcolor: t.grid, zerolinecolor: t.axis, linecolor: t.axis, tickcolor: t.axis, automargin: true, title: { standoff: 8 } };
  return deepMerge({
    paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)",
    font: { family: t.font, color: t.text2, size: 12 },
    margin: { l: 56, r: 16, t: 14, b: 48 },
    xaxis: { ...axis }, yaxis: { ...axis },
    hoverlabel: { bgcolor: t.panel2, bordercolor: t.border, font: { color: t.text, family: t.font } },
    legend: { font: { color: t.text2 }, bgcolor: "rgba(0,0,0,0)" },
  }, extra);
}

function baseConfig(filename) {
  return {
    responsive: true, displaylogo: false, displayModeBar: "hover",
    modeBarButtonsToRemove: ["lasso2d", "select2d"],
    toImageButtonOptions: { format: "png", filename, scale: 2 },
  };
}

// ------------------------------------------------------------------ registry
const registry = new Map();

function draw(el) {
  const entry = registry.get(el);
  if (!entry) return Promise.resolve(null);
  if (typeof window.Plotly === "undefined") {
    el.textContent = "The charting library failed to load. Reload the page.";
    return Promise.resolve(null);
  }
  const spec = entry.build(themeTokens());
  const cam = el.layout?.scene?.camera;                       // keep the user's 3D rotation across re-renders
  if (cam && spec.layout.scene) spec.layout.scene.camera = cam;
  return window.Plotly.react(el, spec.data, spec.layout, baseConfig(entry.filename));
}

export function mount(el, build, filename = "dimenlab-chart") {
  registry.set(el, { build, filename });
  return draw(el);
}

export function unmount(el) {
  registry.delete(el);
  if (window.Plotly && el) window.Plotly.purge(el);
}

export function resizeAll(root = document) {
  if (!window.Plotly) return;
  for (const el of registry.keys()) {
    if (!el.isConnected) { registry.delete(el); continue; }
    if (root.contains(el) && el.offsetParent !== null) window.Plotly.Plots.resize(el);
  }
}

document.addEventListener("dimenlab:theme", () => {
  for (const el of [...registry.keys()]) { if (el.isConnected) draw(el); else registry.delete(el); }
});

export function downloadPng(el, filename, width = 1200, height = 800) {
  if (window.Plotly) return window.Plotly.downloadImage(el, { format: "png", filename, width, height, scale: 2 });
  return Promise.resolve();
}

// ------------------------------------------------------------------- scatter
/**
 * pts: {ids, labels|null, x, y, z|null}.  Returns a promise for the Plotly graph div.
 * opts: labelNames, ordinal, dims (2|3), axisTitles, hoverAxes, clusterLabels, legend, onClick(index), filename.
 */
export function scatter(el, pts, opts = {}) {
  const { labelNames = null, ordinal = false, dims = 2, axisTitles = ["Dimension 1", "Dimension 2", "Dimension 3"],
    hoverAxes = ["dim 1", "dim 2", "dim 3"], clusterLabels = false, legend = true, onClick = null, filename = "dimenlab-embedding" } = opts;
  const n = pts.x.length;
  const groups = new Map();
  for (let i = 0; i < n; i++) {
    const k = pts.labels ? pts.labels[i] : -1;
    if (!groups.has(k)) groups.set(k, []);
    groups.get(k).push(i);
  }
  const keys = [...groups.keys()].sort((a, b) => a - b);

  const build = (t) => {
    const use3d = dims === 3 && Array.isArray(pts.z);
    const type = use3d ? "scatter3d" : n > 3000 ? "scattergl" : "scatter";
    const hover = `<b>%{fullData.name}</b><br>id %{text}<br>${esc(hoverAxes[0])} %{x:.3f}<br>${esc(hoverAxes[1])} %{y:.3f}`
      + (use3d ? `<br>${esc(hoverAxes[2])} %{z:.3f}` : "") + "<extra></extra>";
    const data = keys.map((k) => {
      const idx = groups.get(k);
      const tr = {
        type, mode: "markers", name: k === -1 ? "samples" : esc(labelNames?.[k] ?? `class ${k}`),
        x: idx.map((i) => pts.x[i]), y: idx.map((i) => pts.y[i]), customdata: idx, text: idx.map((i) => esc(pts.ids[i])),
        marker: { size: use3d ? 3.4 : 6, color: classColor(k, ordinal), symbol: classSymbol(k, ordinal), opacity: use3d ? 0.9 : 0.8, line: { width: 0 } },
        hovertemplate: hover,
      };
      if (use3d) tr.z = idx.map((i) => pts.z[i]);
      return tr;
    });
    const narrow = el.clientWidth < 640;
    const layout = baseLayout(t, {
      showlegend: legend && keys.length > 1,
      legend: narrow ? { orientation: "h", y: -0.22, itemsizing: "constant" } : { itemsizing: "constant" },
      margin: narrow ? { l: 48, r: 10, t: 10, b: 90 } : { l: 56, r: 16, t: 10, b: 48 },
      hovermode: "closest",
    });
    if (use3d) {
      const ax = (title) => ({ title: { text: esc(title) }, gridcolor: t.grid, zerolinecolor: t.axis, linecolor: t.axis, color: t.text2, backgroundcolor: "rgba(0,0,0,0)", showbackground: false });
      layout.scene = { xaxis: ax(axisTitles[0]), yaxis: ax(axisTitles[1]), zaxis: ax(axisTitles[2]), bgcolor: "rgba(0,0,0,0)", aspectmode: "cube" };
      layout.margin = { l: 0, r: 0, t: 0, b: narrow ? 70 : 0 };
      delete layout.xaxis; delete layout.yaxis;
    } else {
      layout.xaxis.title = { text: esc(axisTitles[0]), standoff: 8 };
      layout.yaxis.title = { text: esc(axisTitles[1]), standoff: 8 };
      layout.xaxis.zeroline = false; layout.yaxis.zeroline = false;
      if (clusterLabels && pts.labels) {
        layout.annotations = keys.map((k) => {
          const idx = groups.get(k);
          return { x: median(idx.map((i) => pts.x[i])), y: median(idx.map((i) => pts.y[i])), text: esc(labelNames?.[k] ?? k), showarrow: false,
            font: { size: 11, color: t.text }, bgcolor: withAlpha(t.panel, 0.78), borderpad: 2, bordercolor: "rgba(0,0,0,0)" };
        });
      }
    }
    return { data, layout };
  };

  return mount(el, build, filename).then((gd) => {
    if (gd && onClick) {
      gd.removeAllListeners?.("plotly_click");
      gd.on("plotly_click", (ev) => {
        const p = ev.points?.[0];
        if (p && Number.isInteger(p.customdata)) onClick(p.customdata);
      });
    }
    return gd;
  });
}

// ---------------------------------------------------------------- generic charts
export function bar(el, { x, y, colors = null, xTitle = "", yTitle = "", filename = "dimenlab-bar", horizontal = false, hoverFmt = "%{y}", range = null, text = null }) {
  return mount(el, (t) => ({
    data: [{ type: "bar", orientation: horizontal ? "h" : "v", x: horizontal ? y : x, y: horizontal ? x : y,
      marker: { color: colors || t.accent, line: { width: 0 } }, text, textposition: text ? "outside" : undefined, cliponaxis: false,
      hovertemplate: `%{${horizontal ? "y" : "x"}}<br>${hoverFmt}<extra></extra>` }],
    layout: baseLayout(t, { xaxis: { title: { text: esc(xTitle) } }, yaxis: { title: { text: esc(yTitle) }, range }, bargap: 0.25, showlegend: false }),
  }), filename);
}

/** series: [{name, x, y, color?, dash?, mode?}]; extra(t) may return {shapes, annotations}. */
export function lines(el, { series, xTitle = "", yTitle = "", logY = false, extra = null, filename = "dimenlab-lines", legend = true, yRange = null, xRange = null, xLog = false }) {
  return mount(el, (t) => {
    const data = series.map((s, i) => ({
      type: "scatter", mode: s.mode || "lines", name: esc(s.name), x: s.x, y: s.y,
      line: { color: s.color || seriesColor(i), width: 2, dash: s.dash || "solid" },
      marker: { color: s.color || seriesColor(i), size: 8, line: { color: t.panel, width: 2 } },
      hovertemplate: `${esc(s.name)}<br>${esc(s.xLabel || xTitle || "x")} %{x}<br>%{y:.6g}<extra></extra>`,
    }));
    const layout = baseLayout(t, {
      xaxis: { title: { text: esc(xTitle) }, type: xLog ? "log" : "linear", range: xRange },
      yaxis: { title: { text: esc(yTitle) }, type: logY ? "log" : "linear", range: yRange },
      showlegend: legend && series.length > 1, legend: { orientation: "h", y: 1.12, x: 0 }, hovermode: "x unified",
    });
    if (extra) Object.assign(layout, extra(t));
    return { data, layout };
  }, filename);
}

export function heat(el, { z, x, y, xTitle = "", yTitle = "", colorbarTitle = "", filename = "dimenlab-heatmap", symmetric = true, zmin = null, zmax = null, hoverLabel = "value" }) {
  return mount(el, (t) => {
    let lo = zmin, hi = zmax;
    if (symmetric && lo === null) { const m = Math.max(...z.flat().map(Math.abs), 1e-12); lo = -m; hi = m; }
    return {
      data: [{ type: "heatmap", z, x, y, zmin: lo ?? undefined, zmax: hi ?? undefined, zmid: symmetric ? 0 : undefined,
        colorscale: symmetric ? [[0, seriesColor(0)], [0.5, t.mid], [1, seriesColor(7)]] : [[0, t.panel2], [1, seriesColor(0)]],
        colorbar: { title: { text: esc(colorbarTitle), side: "right" }, tickfont: { color: t.text2 }, outlinewidth: 0, thickness: 12 },
        hovertemplate: `${esc(yTitle || "row")} %{y}<br>${esc(xTitle || "column")} %{x}<br>${esc(hoverLabel)} %{z:.3f}<extra></extra>` }],
      layout: baseLayout(t, { xaxis: { title: { text: esc(xTitle) }, automargin: true, tickangle: -45 }, yaxis: { title: { text: esc(yTitle) }, autorange: "reversed", automargin: true }, margin: { l: 80, r: 10, t: 10, b: 80 } }),
    };
  }, filename);
}

export function hist(el, { counts, edges, xTitle = "", filename = "dimenlab-histogram", yTitle = "count" }) {
  const centers = counts.map((_, i) => (edges[i] + edges[i + 1]) / 2);
  const widths = counts.map((_, i) => (edges[i + 1] - edges[i]) * 0.94);
  return mount(el, (t) => ({
    data: [{ type: "bar", x: centers, y: counts, width: widths, marker: { color: seriesColor(0), line: { width: 0 } },
      hovertemplate: `${esc(xTitle || "value")} %{x:.3g}<br>${esc(yTitle)} %{y}<extra></extra>` }],
    layout: baseLayout(t, { xaxis: { title: { text: esc(xTitle) } }, yaxis: { title: { text: esc(yTitle) } }, bargap: 0, showlegend: false, margin: { l: 48, r: 10, t: 8, b: 40 } }),
  }), filename);
}
