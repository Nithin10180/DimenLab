/* Point inspector: click a point in an embedding to see the original item and its known dataset label.
   Built-in datasets are looked up server-side by row id; uploaded files are never stored, so for those
   the inspector can only show what the browser already has (id, label, coordinates). */

import { h, clear, icon, fmt } from "./app.js";
import { apiGet } from "./api.js";
import { classColor } from "./charts.js";

export class Inspector {
  constructor(root) {
    this.root = root;
    this.ctx = null;
    this.seq = 0;
    this.empty();
  }

  /** ctx: {pts, datasetId, labelNames, ordinal, custom, hoverAxes} */
  setContext(ctx) {
    this.ctx = ctx;
    this.seq++;
    this.empty();
  }

  empty() {
    const custom = this.ctx?.custom;
    clear(this.root).append(
      h("h3", { text: "Inspect a point" }),
      h("p", { class: "small muted", text: custom
        ? "Click a point to see its row id, label and coordinates. Uploaded data is not stored, so original values cannot be looked up."
        : "Click any point to see the original item and its known label. Hover shows the row id and class." }));
  }

  async show(index) {
    const ctx = this.ctx;
    if (!ctx) return;
    const { pts } = ctx;
    const id = pts.ids[index];
    const label = pts.labels ? pts.labels[index] : null;
    const mySeq = ++this.seq;
    const coords = [pts.x[index], pts.y[index], pts.z ? pts.z[index] : null].filter((v) => v !== null).map((v) => fmt.num(v, 3)).join(", ");
    const labelName = label === null ? null : ctx.labelNames?.[label] ?? String(label);

    const frame = h("div", { "aria-live": "polite" });
    clear(this.root).append(h("h3", { text: "Selected point" }), frame);
    const facts = h("dl", {},
      h("dt", { text: "row id" }), h("dd", { text: String(id) }),
      label !== null ? [h("dt", { text: "label" }), h("dd", {}, h("span", { class: "swatch", style: `background:${classColor(label, ctx.ordinal)}` }), `${labelName} (${label})`)] : null,
      h("dt", { text: "position" }), h("dd", { text: coords }));
    frame.append(h("p", { class: "small faint", text: "Loading original item…" }), facts);

    if (ctx.custom) {
      frame.firstChild.textContent = "Uploaded data is not stored, so the original row is not available here.";
      return;
    }
    try {
      const res = await apiGet(`/api/datasets/${encodeURIComponent(ctx.datasetId)}/rows/${encodeURIComponent(id)}`);
      if (mySeq !== this.seq) return; // a newer click superseded this one
      const d = res.data;
      let visual;
      if (d.image) {
        visual = h("figure", {}, h("img", { src: d.image, alt: `Original ${d.label_name ?? "item"} image`, width: 140, height: 140 }),
          h("figcaption", {}, "Known dataset label: ", h("strong", { text: d.label_name ?? "none" })));
      } else if (d.features) {
        visual = h("div", {}, h("p", { class: "small muted", text: "Original feature values" }),
          h("dl", {}, Object.entries(d.features).slice(0, 12).flatMap(([k, v]) => [h("dt", { text: k }), h("dd", { text: fmt.num(v, 3) })])));
      }
      clear(frame).append(visual || null, facts, h("p", { class: "small faint", text: "The label is the dataset's ground truth, not a model prediction." }));
    } catch (err) {
      if (mySeq !== this.seq) return;
      frame.firstChild.textContent = err.message;
    }
  }
}
