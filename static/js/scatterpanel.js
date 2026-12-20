/* Reusable embedding panel: scatter chart + 2D/3D toggle + cluster labels + PNG download + point inspector.
   Markup comes from the scatter_panel macro in templates/_panels.html. */

import { $, $$, esc } from "./app.js";
import { scatter, downloadPng, resizeAll } from "./charts.js";
import { Inspector } from "./inspector.js";

export class ScatterPanel {
  constructor(root) {
    this.root = root;
    this.chart = $('[data-role="chart"]', root);
    this.caption = $('[data-role="caption"]', root);
    this.subtitle = $('[data-role="subtitle"]', root);
    this.clusters = $('[data-role="clusters"]', root);
    this.png = $('[data-role="png"]', root);
    this.radios = $$('input[type="radio"]', root);
    this.inspector = new Inspector($('[data-role="inspector"]', root));
    this.state = null;
    this.radios.forEach((r) => r.addEventListener("change", () => this.render()));
    this.clusters?.addEventListener("change", () => this.render());
    this.png?.addEventListener("click", () => downloadPng(this.chart, this.state?.filename || "dimenlab-embedding"));
  }

  get dims() {
    const checked = this.radios.find((r) => r.checked);
    return checked ? Number(checked.value) : 2;
  }

  /** s: {pts, labelNames, ordinal, datasetId, custom, axisTitles, hoverAxes, caption, subtitle, filename} */
  set(s) {
    this.state = s;
    const has3d = Array.isArray(s.pts.z);
    const three = this.radios.find((r) => r.value === "3");
    if (three) {
      three.disabled = !has3d;
      three.parentElement.title = has3d ? "" : "This result has only 2 output dimensions. Choose 3D in the parameters and run again.";
      if (!has3d) { const two = this.radios.find((r) => r.value === "2"); if (two) two.checked = true; }
    }
    if (this.subtitle) this.subtitle.textContent = s.subtitle || "";
    if (this.caption) this.caption.textContent = s.caption || "";
    this.inspector.setContext({ pts: s.pts, datasetId: s.datasetId, labelNames: s.labelNames, ordinal: s.ordinal, custom: !!s.custom });
    return this.render();
  }

  render() {
    const s = this.state;
    if (!s) return Promise.resolve();
    const dims = this.dims === 3 && Array.isArray(s.pts.z) ? 3 : 2;
    if (this.clusters) {
      const ok = dims === 2 && !!s.pts.labels;
      this.clusters.disabled = !ok;
      this.clusters.parentElement.title = ok ? "" : "Cluster labels are shown on 2D plots of labelled data.";
    }
    return scatter(this.chart, s.pts, {
      labelNames: s.labelNames, ordinal: s.ordinal, dims, axisTitles: s.axisTitles, hoverAxes: s.hoverAxes,
      clusterLabels: !!this.clusters?.checked && dims === 2, filename: s.filename || "dimenlab-embedding",
      onClick: (index) => this.inspector.show(index),
    }).then((gd) => { resizeAll(this.root); return gd; });
  }
}

export { esc };
