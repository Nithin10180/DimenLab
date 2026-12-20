/* Learn page: table-of-contents highlighting and two small illustrations that run entirely in the browser
   on SIMULATED data (both are labelled as such on the page). Nothing here is sent to the server. */

import { $, $$, fmt } from "./app.js";
import { baseLayout, lines, mount } from "./charts.js";

// ---------------------------------------------------------------------- helpers
function rng(seed) {                                   // mulberry32: small, fast, seedable
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
function normal(rand) {                                // Box-Muller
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
      links.forEach((a) => { const on = a.getAttribute("href") === `#${e.target.id}`; a.classList.toggle("active", on); if (on) a.setAttribute("aria-current", "true"); else a.removeAttribute("aria-current"); });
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
  lines($("#cd-chart"), { series: [{ name: "Relative contrast", x: DIMS, y, mode: "lines+markers" }], xTitle: "Dimension d (log scale)", yTitle: "Relative contrast (log scale)", logY: true, xLog: true, legend: false, filename: "dimenlab-distance-concentration" });
  const first = y[1], last = y[y.length - 1];
  $("#cd-readout").textContent = `${n} random points, seed ${seed}. At d = 2 the farthest pair is ${fmt.num(1 + first, 1)} times as far apart as the nearest pair; at d = 1000 only ${fmt.num(1 + last, 2)} times. Uniform random data is the textbook case; real data with structure concentrates less, but the effect is why neighbours get harder to define as features multiply.`;
}
$("#cd-n").addEventListener("input", (e) => { $("#cd-n-out").textContent = e.target.value; });
$("#cd-run").addEventListener("click", runContrast);

// ------------------------------------------------------ demo 2: projection angle
const P = { pts: [], cov: null, theta1: 0, total: 0, seed: 11 };

function makeCloud(seed) {
  const rand = rng(seed), n = 90, a = 2.2, b = 0.6, rot = ((18 + (seed % 5) * 9) * Math.PI) / 180;
  const c = Math.cos(rot), s = Math.sin(rot);
  let pts = Array.from({ length: n }, () => { const u = a * normal(rand), v = b * normal(rand); return [c * u - s * v, s * u + c * v]; });
  const mx = pts.reduce((t, p) => t + p[0], 0) / n, my = pts.reduce((t, p) => t + p[1], 0) / n;
  pts = pts.map(([x, y]) => [x - mx, y - my]);
  let sxx = 0, sxy = 0, syy = 0;
  for (const [x, y] of pts) { sxx += x * x; sxy += x * y; syy += y * y; }
  const cov = { xx: sxx / (n - 1), xy: sxy / (n - 1), yy: syy / (n - 1) };
  let th = 0.5 * Math.atan2(2 * cov.xy, cov.xx - cov.yy);          // direction of the largest eigenvector
  th = ((th * 180) / Math.PI + 180) % 180;
  Object.assign(P, { pts, cov, theta1: th, total: cov.xx + cov.yy });
}

function drawProjection() {
  const deg = Number($("#pj-angle").value), th = (deg * Math.PI) / 180, u = [Math.cos(th), Math.sin(th)];
  $("#pj-angle-out").textContent = `${deg}°`;
  const { pts, cov, total } = P;
  const along = cov.xx * u[0] * u[0] + 2 * cov.xy * u[0] * u[1] + cov.yy * u[1] * u[1];
  const left = total - along;
  const R = Math.ceil(Math.max(...pts.map(([x, y]) => Math.hypot(x, y))) + 0.5);
  const proj = pts.map(([x, y]) => { const t = x * u[0] + y * u[1]; return [t * u[0], t * u[1]]; });
  mount($("#pj-chart"), (t) => {
    const segX = [], segY = [];
    pts.forEach(([x, y], i) => { segX.push(x, proj[i][0], null); segY.push(y, proj[i][1], null); });
    return {
      data: [
        { type: "scatter", mode: "lines", x: segX, y: segY, line: { color: t.text3, width: 1 }, opacity: 0.6, hoverinfo: "skip", name: "discarded part" },
        { type: "scatter", mode: "lines", x: [-R * u[0], R * u[0]], y: [-R * u[1], R * u[1]], line: { color: t.violet, width: 2.5 }, hoverinfo: "skip", name: "direction" },
        { type: "scatter", mode: "markers", x: pts.map((p) => p[0]), y: pts.map((p) => p[1]), marker: { color: t.accent, size: 7, line: { color: t.panel, width: 1 } }, hoverinfo: "skip", name: "points" },
        { type: "scatter", mode: "markers", x: proj.map((p) => p[0]), y: proj.map((p) => p[1]), marker: { color: t.violet, size: 5 }, hoverinfo: "skip", name: "projections" },
      ],
      layout: baseLayout(t, { xaxis: { range: [-R, R], title: { text: "feature 1" } }, yaxis: { range: [-R, R], title: { text: "feature 2" }, scaleanchor: "x", scaleratio: 1 }, showlegend: false }),
    };
  }, "dimenlab-projection-demo");
  const gap = Math.abs(deg - P.theta1);
  const near = Math.min(gap, 180 - gap) < 1.5;
  $("#pj-readout").textContent = `Variance kept along the line: ${fmt.num(along, 2)} (${fmt.num((along / total) * 100, 1)}% of the total ${fmt.num(total, 2)}). Variance thrown away: ${fmt.num(left, 2)}. `
    + `The first principal component of this cloud points at ${fmt.num(P.theta1, 0)}°${near ? ", and you are on it: no other direction keeps more variance." : "."}`;
}

$("#pj-angle").addEventListener("input", drawProjection);
$("#pj-snap").addEventListener("click", () => { $("#pj-angle").value = String(Math.round(P.theta1) % 180); drawProjection(); });
$("#pj-new").addEventListener("click", () => { P.seed += 1; makeCloud(P.seed); drawProjection(); });

makeCloud(P.seed);
drawProjection();
runContrast();
