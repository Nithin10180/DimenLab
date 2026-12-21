/* Learn page: TOC highlighting, distance-concentration simulation, interactive PCA explorer
   (covariance matrix, eigenvalues, eigenvectors, rotation & MSE), and step-by-step 6x6 SVD
   low-rank matrix reconstruction demo. All simulated locally in the browser. */

import { $, $$, clear, fmt, h, kvList } from "./app.js";
import { bar, baseLayout, lines, mount } from "./charts.js";

// ---------------------------------------------------------------------- helpers
function rng(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
function normal(rand) {
  const u = 1 - rand(), v = rand();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

// ------------------------------------------------------------------- TOC highlight
const links = $$("#toc-list a");
const sections = links.map((a) => document.getElementById(a.getAttribute("href").slice(1))).filter(Boolean);
if ("IntersectionObserver" in window && sections.length) {
  const io = new IntersectionObserver((entries) => {
    for (const e of entries) {
      if (!e.isIntersecting) continue;
      links.forEach((a) => {
        const on = a.getAttribute("href") === `#${e.target.id}`;
        a.classList.toggle("active", on);
        if (on) a.setAttribute("aria-current", "true"); else a.removeAttribute("aria-current");
      });
    }
  }, { rootMargin: "-10% 0px -80% 0px" });
  sections.forEach((s) => io.observe(s));
}

// ------------------------------------------------- demo 1: distance concentration
const DIMS = [1, 2, 3, 5, 10, 20, 50, 100, 200, 500, 1000];

function relativeContrast(n, d, rand) {
  const X = new Float64Array(n * d);
  for (let i = 0; i < X.length; i++) X[i] = rand();
  let dmin = Infinity, dmax = 0;
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      let s = 0;
      const a = i * d, b = j * d;
      for (let k = 0; k < d; k++) { const t = X[a + k] - X[b + k]; s += t * t; }
      if (s < dmin) dmin = s;
      if (s > dmax) dmax = s;
    }
  }
  const lo = Math.sqrt(dmin), hi = Math.sqrt(dmax);
  return lo === 0 ? NaN : (hi - lo) / lo;
}

function runContrast() {
  const n = Number($("#cd-n").value), seed = Number($("#cd-seed").value) || 0;
  const rand = rng(seed);
  const y = DIMS.map((d) => relativeContrast(n, d, rand));
  lines($("#cd-chart"), {
    series: [{ name: "Relative contrast", x: DIMS, y, mode: "lines+markers" }],
    xTitle: "Dimension d (log scale)", yTitle: "Relative contrast (log scale)",
    logY: true, xLog: true, legend: false, filename: "dimenlab-distance-concentration",
  });
  const first = y[1], last = y[y.length - 1];
  $("#cd-readout").textContent = `${n} random points, seed ${seed}. At d = 2 the farthest pair is ${fmt.num(1 + first, 1)}× as far apart as the nearest pair; at d = 1000 only ${fmt.num(1 + last, 2)}×.`;
}
$("#cd-n").addEventListener("input", (e) => { $("#cd-n-out").textContent = e.target.value; });
$("#cd-run").addEventListener("click", runContrast);

// ------------------------------------------------------ demo 2: interactive PCA
const P = { pts: [], cov: null, lam1: 0, lam2: 0, v1: [1, 0], v2: [0, 1], theta1: 0, total: 0, seed: 11, dataset: "correlated" };

function makeCloud(seed, kind) {
  const rand = rng(seed), n = 90;
  let a = 2.2, b = 0.55, deg = 28 + (seed % 5) * 6;
  if (kind === "diagonal") { a = 2.4; b = 0.45; deg = 132 - (seed % 4) * 6; }
  else if (kind === "circular") { a = 1.4; b = 1.2; deg = 45; }
  const rot = (deg * Math.PI) / 180, c = Math.cos(rot), s = Math.sin(rot);
  let pts = Array.from({ length: n }, () => { const u = a * normal(rand), v = b * normal(rand); return [c * u - s * v, s * u + c * v]; });
  const mx = pts.reduce((t, p) => t + p[0], 0) / n, my = pts.reduce((t, p) => t + p[1], 0) / n;
  pts = pts.map(([x, y]) => [x - mx, y - my]);
  let sxx = 0, sxy = 0, syy = 0;
  for (const [x, y] of pts) { sxx += x * x; sxy += x * y; syy += y * y; }
  const cov = { xx: sxx / (n - 1), xy: sxy / (n - 1), yy: syy / (n - 1) };
  const tr = cov.xx + cov.yy;
  const disc = Math.sqrt(Math.max(0, (cov.xx - cov.yy) ** 2 + 4 * cov.xy ** 2));
  const lam1 = 0.5 * (tr + disc), lam2 = 0.5 * (tr - disc);
  let th = 0.5 * Math.atan2(2 * cov.xy, cov.xx - cov.yy);
  th = ((th * 180) / Math.PI + 180) % 180;
  const rad = (th * Math.PI) / 180;
  const v1 = [Math.cos(rad), Math.sin(rad)], v2 = [-Math.sin(rad), Math.cos(rad)];
  Object.assign(P, { pts, cov, lam1, lam2, v1, v2, theta1: th, total: tr, seed, dataset: kind });
}

function drawProjection() {
  const deg = Number($("#pj-angle").value), th = (deg * Math.PI) / 180, u = [Math.cos(th), Math.sin(th)];
  const viewMode = $$('input[name="pj-view"]').find((r) => r.checked)?.value || "original";
  $("#pj-angle-out").textContent = `${deg}°`;
  const { pts, cov, lam1, lam2, v1, v2, total } = P;
  const along = cov.xx * u[0] * u[0] + 2 * cov.xy * u[0] * u[1] + cov.yy * u[1] * u[1];
  const left = Math.max(0, total - along);
  // 1D projection MSE per coordinate (2 features total) equals mean squared perpendicular distance / 2
  const reconMse = left * ((pts.length - 1) / pts.length) / 2;
  const R = Math.ceil(Math.max(...pts.map(([x, y]) => Math.hypot(x, y))) + 0.5);

  mount($("#pj-chart"), (t) => {
    if (viewMode === "rotated") {
      const zPts = pts.map(([x, y]) => [x * v1[0] + y * v1[1], x * v2[0] + y * v2[1]]);
      const segX = [], segY = [];
      zPts.forEach(([z1, z2]) => { segX.push(z1, z1, null); segY.push(z2, 0, null); });
      return {
        data: [
          { type: "scatter", mode: "lines", x: segX, y: segY, line: { color: t.text3, width: 1 }, opacity: 0.5, hoverinfo: "skip", name: "PC2 residual" },
          { type: "scatter", mode: "lines", x: [-R, R], y: [0, 0], line: { color: t.violet, width: 2.5 }, hoverinfo: "skip", name: "PC1 axis" },
          { type: "scatter", mode: "markers", x: zPts.map((p) => p[0]), y: zPts.map((p) => p[1]), marker: { color: t.accent, size: 7, line: { color: t.panel, width: 1 } }, hoverinfo: "skip", name: "rotated points" },
          { type: "scatter", mode: "markers", x: zPts.map((p) => p[0]), y: zPts.map(() => 0), marker: { color: t.violet, size: 5 }, hoverinfo: "skip", name: "PC1 projection" },
        ],
        layout: baseLayout(t, { xaxis: { range: [-R, R], title: { text: `PC1 (${((lam1 / total) * 100).toFixed(1)}% var)` } }, yaxis: { range: [-R, R], title: { text: `PC2 (${((lam2 / total) * 100).toFixed(1)}% var)` }, scaleanchor: "x", scaleratio: 1 }, showlegend: false }),
      };
    }
    const proj = pts.map(([x, y]) => { const s = x * u[0] + y * u[1]; return [s * u[0], s * u[1]]; });
    const segX = [], segY = [];
    pts.forEach(([x, y], i) => { segX.push(x, proj[i][0], null); segY.push(y, proj[i][1], null); });
    return {
      data: [
        { type: "scatter", mode: "lines", x: segX, y: segY, line: { color: t.text3, width: 1 }, opacity: 0.55, hoverinfo: "skip", name: "discarded" },
        { type: "scatter", mode: "lines", x: [-R * 0.85 * v1[0], R * 0.85 * v1[0]], y: [-R * 0.85 * v1[1], R * 0.85 * v1[1]], line: { color: t.teal, width: 1.5, dash: "dot" }, hoverinfo: "skip", name: "true PC1" },
        { type: "scatter", mode: "lines", x: [-R * u[0], R * u[0]], y: [-R * u[1], R * u[1]], line: { color: t.violet, width: 2.5 }, hoverinfo: "skip", name: "selected axis" },
        { type: "scatter", mode: "markers", x: pts.map((p) => p[0]), y: pts.map((p) => p[1]), marker: { color: t.accent, size: 7, line: { color: t.panel, width: 1 } }, hoverinfo: "skip", name: "original" },
        { type: "scatter", mode: "markers", x: proj.map((p) => p[0]), y: proj.map((p) => p[1]), marker: { color: t.violet, size: 5 }, hoverinfo: "skip", name: "projected" },
      ],
      layout: baseLayout(t, { xaxis: { range: [-R, R], title: { text: "feature 1 (centred)" } }, yaxis: { range: [-R, R], title: { text: "feature 2 (centred)" }, scaleanchor: "x", scaleratio: 1 }, showlegend: false }),
    };
  }, "dimenlab-projection-demo");

  clear($("#pj-stats")).append(
    kvList([
      ["Covariance Σ (2×2)", `[[${cov.xx.toFixed(2)}, ${cov.xy.toFixed(2)}], [${cov.xy.toFixed(2)}, ${cov.yy.toFixed(2)}]]`],
      ["Eigenvalue λ₁ (PC1)", `${lam1.toFixed(3)} (${((lam1 / total) * 100).toFixed(1)}% var)`],
      ["Eigenvalue λ₂ (PC2)", `${lam2.toFixed(3)} (${((lam2 / total) * 100).toFixed(1)}% var)`],
    ]),
    kvList([
      ["Eigenvector v₁ (PC1)", `[${v1[0].toFixed(3)}, ${v1[1].toFixed(3)}] (${P.theta1.toFixed(0)}°)`],
      ["Variance kept along axis", `${along.toFixed(3)} (${((along / total) * 100).toFixed(1)}%)`],
      ["Reconstruction MSE (1D)", `${reconMse.toFixed(4)} per coordinate`],
    ])
  );
  const gap = Math.abs(deg - P.theta1);
  const near = Math.min(gap, 180 - gap) < 1.5;
  $("#pj-readout").textContent = viewMode === "rotated"
    ? "In rotated PC coordinates, features are uncorrelated (covariance off-diagonal = 0) and dropping PC2 minimizes MSE."
    : `Dotted teal line = true PC1 (${P.theta1.toFixed(0)}°). Solid violet line = your axis (${deg}°)${near ? " — optimal!" : "; click Snap to PC1 to minimize reconstruction MSE."}`;
}

$("#pj-angle").addEventListener("input", drawProjection);
$("#pj-dataset").addEventListener("change", (e) => { makeCloud(P.seed, e.target.value); drawProjection(); });
$("#pj-snap").addEventListener("click", () => { $("#pj-angle").value = String(Math.round(P.theta1) % 180); drawProjection(); });
$("#pj-new").addEventListener("click", () => { P.seed += 1; makeCloud(P.seed, P.dataset); drawProjection(); });
$$('input[name="pj-view"]').forEach((r) => r.addEventListener("change", drawProjection));

// ------------------------------------------------------ demo 3: 6x6 SVD step-by-step
const MAT_PRESETS = {
  cross: [
    [0.1, 0.2, 0.9, 0.9, 0.2, 0.1],
    [0.2, 0.3, 0.9, 0.9, 0.3, 0.2],
    [0.9, 0.9, 1.0, 1.0, 0.9, 0.9],
    [0.9, 0.9, 1.0, 1.0, 0.9, 0.9],
    [0.2, 0.3, 0.8, 0.8, 0.4, 0.3],
    [0.1, 0.2, 0.7, 0.7, 0.5, 0.6],
  ],
  block: [
    [1.0, 1.0, 0.9, 0.2, 0.1, 0.0],
    [1.0, 0.9, 0.8, 0.2, 0.1, 0.0],
    [0.9, 0.8, 0.7, 0.3, 0.2, 0.1],
    [0.2, 0.2, 0.3, 0.8, 0.9, 0.8],
    [0.1, 0.1, 0.2, 0.9, 1.0, 0.9],
    [0.0, 0.0, 0.1, 0.8, 0.9, 0.8],
  ],
  stripes: Array.from({ length: 6 }, (_, i) => Array.from({ length: 6 }, (_, j) => Number((0.5 + 0.45 * Math.sin((i + j) * 0.95)).toFixed(2)))),
};

// Pure-JS symmetric Jacobi eigendecomposition (exact to machine precision for 6x6).
function jacobiEigSym(mat) {
  const n = mat.length;
  const A = mat.map((r) => r.slice());
  const V = Array.from({ length: n }, (_, i) => Array.from({ length: n }, (__, j) => (i === j ? 1 : 0)));
  for (let iter = 0; iter < 80; iter++) {
    let p = 0, q = 1, maxOff = 0;
    for (let i = 0; i < n; i++) {
      for (let j = i + 1; j < n; j++) {
        const av = Math.abs(A[i][j]);
        if (av > maxOff) { maxOff = av; p = i; q = j; }
      }
    }
    if (maxOff < 1e-12) break;
    const app = A[p][p], aqq = A[q][q], apq = A[p][q];
    const phi = 0.5 * Math.atan2(2 * apq, aqq - app);
    const c = Math.cos(phi), s = Math.sin(phi);
    for (let i = 0; i < n; i++) {
      if (i === p || i === q) continue;
      const aip = A[i][p], aiq = A[i][q];
      A[i][p] = A[p][i] = c * aip - s * aiq;
      A[i][q] = A[q][i] = s * aip + c * aiq;
    }
    A[p][p] = c * c * app - 2 * s * c * apq + s * s * aqq;
    A[q][q] = s * s * app + 2 * s * c * apq + c * c * aqq;
    A[p][q] = A[q][p] = 0;
    for (let i = 0; i < n; i++) {
      const vip = V[i][p], viq = V[i][q];
      V[i][p] = c * vip - s * viq;
      V[i][q] = s * vip + c * viq;
    }
  }
  const pairs = Array.from({ length: n }, (_, i) => ({ val: Math.max(0, A[i][i]), vec: V.map((row) => row[i]) }));
  pairs.sort((x, y) => y.val - x.val);
  return pairs;
}

function svd6x6(A) {
  const n = A.length;
  const AtA = Array.from({ length: n }, (_, i) => Array.from({ length: n }, (__, j) => {
    let s = 0;
    for (let r = 0; r < n; r++) s += A[r][i] * A[r][j];
    return s;
  }));
  const eig = jacobiEigSym(AtA);
  const sigmas = [], us = [], vs = [];
  for (const { val, vec } of eig) {
    const sig = Math.sqrt(val);
    sigmas.push(sig);
    vs.push(vec);
    const u = Array(n).fill(0);
    if (sig > 1e-10) {
      for (let i = 0; i < n; i++) {
        let s = 0;
        for (let j = 0; j < n; j++) s += A[i][j] * vec[j];
        u[i] = s / sig;
      }
    }
    us.push(u);
  }
  return { sigmas, us, vs };
}

function renderMatrixCard(title, sub, mat, mode = "val") {
  const maxAbs = Math.max(0.01, ...mat.flat().map((v) => Math.abs(v)));
  const cells = mat.flat().map((v) => {
    let bg, fg;
    if (mode === "err") {
      const t = Math.min(1, Math.abs(v) / 0.5);
      bg = `rgba(249, 115, 22, ${0.1 + 0.78 * t})`;
      fg = t > 0.55 ? "#fff" : "var(--text)";
    } else if (mode === "signed") {
      const t = Math.min(1, Math.abs(v) / maxAbs);
      bg = v >= 0 ? `rgba(6, 182, 212, ${0.12 + 0.65 * t})` : `rgba(239, 68, 68, ${0.12 + 0.65 * t})`;
      fg = t > 0.6 ? "#fff" : "var(--text)";
    } else {
      const lum = Math.max(0, Math.min(1, v));
      bg = `rgba(79, 70, 229, ${0.07 + 0.68 * lum})`;
      fg = lum > 0.58 ? "#ffffff" : "var(--text)";
    }
    return h("div", { class: "matrix-cell", style: `background:${bg};color:${fg}`, text: v.toFixed(2) });
  });
  return h("div", { class: "stack", style: "gap:6px;align-items:center" },
    h("div", { class: "small", style: "text-align:center" }, h("strong", { text: title }), h("div", { class: "faint", text: sub })),
    h("div", { class: "matrix-grid" }, ...cells));
}

function drawSvdDemo() {
  const preset = $("#svd-preset").value;
  const k = Number($("#svd-k").value);
  $("#svd-k-out").textContent = String(k);
  const A = MAT_PRESETS[preset];
  const { sigmas, us, vs } = svd6x6(A);
  const totSq = sigmas.reduce((acc, s) => acc + s * s, 0);
  const keptSq = sigmas.slice(0, k).reduce((acc, s) => acc + s * s, 0);
  const energyPct = totSq > 0 ? (keptSq / totSq) * 100 : 100;

  const Ak = Array.from({ length: 6 }, () => Array(6).fill(0));
  const Err = Array.from({ length: 6 }, () => Array(6).fill(0));
  for (let i = 0; i < 6; i++) {
    for (let j = 0; j < 6; j++) {
      let s = 0;
      for (let r = 0; r < k; r++) s += sigmas[r] * us[r][i] * vs[r][j];
      Ak[i][j] = s;
      Err[i][j] = Math.abs(A[i][j] - s);
    }
  }
  const mse = Err.flat().reduce((acc, e) => acc + e * e, 0) / 36;
  clear($("#svd-matrices")).append(
    renderMatrixCard("Original matrix A", "6 × 6 (36 values)", A, "val"),
    renderMatrixCard(`Approximation Aₖ (k=${k})`, `sum of ${k} rank-1 layer${k > 1 ? "s" : ""}`, Ak, "val"),
    renderMatrixCard("Error |A − Aₖ|", `MSE = ${mse.toFixed(5)}`, Err, "err"),
  );

  bar($("#svd-sigma-chart"), {
    x: sigmas.map((_, i) => `σ${i + 1}`),
    y: sigmas.map((s) => Number(s.toFixed(4))),
    colors: sigmas.map((_, i) => (i < k ? "#4f46e5" : "#cbd5e1")),
    yTitle: "Singular value σᵢ",
    hoverFmt: "%{x}: %{y:.4f}",
    text: sigmas.map((s) => s.toFixed(2)),
    filename: "dimenlab-svd-demo-sigmas",
  });
  $("#svd-readout").textContent = `Rank k=${k} keeps ${energyPct.toFixed(2)}% of Frobenius energy (σ₁..σ${k} highlighted in indigo). Reconstruction MSE = ${mse.toFixed(5)}. Storage cost: ${k}×(6+6+1) = ${k * 13} floats vs 36 original floats (notice k≥3 actually exceeds 36!).`;
}

$("#svd-preset").addEventListener("change", drawSvdDemo);
$("#svd-k").addEventListener("input", drawSvdDemo);
$("#svd-prev").addEventListener("click", () => { const el = $("#svd-k"); el.value = String(Math.max(1, Number(el.value) - 1)); drawSvdDemo(); });
$("#svd-next").addEventListener("click", () => { const el = $("#svd-k"); el.value = String(Math.min(6, Number(el.value) + 1)); drawSvdDemo(); });

// Init
makeCloud(P.seed, P.dataset);
drawProjection();
runContrast();
drawSvdDemo();
