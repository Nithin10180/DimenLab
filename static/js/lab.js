/* Form-driven laboratory controller shared by the PCA, t-SNE, UMAP, comparison and custom-upload pages.

   Flow: page loads -> precomputed demo is shown (clearly labelled) -> "Run analysis" sends the form to the
   server and replaces it with a live result. Nothing heavy ever runs on a slider move. */

import { $, $$, h, clear, config, errorNotice, fmt, icon, toast } from "./app.js";
import { apiGet, labRequest } from "./api.js";

function cast(value, type) {
  if (type === "int") return Number.parseInt(value, 10);
  if (type === "float") return Number.parseFloat(value);
  if (type === "auto") return value.toLowerCase() === "auto" ? "auto" : Number.parseFloat(value);
  return value;
}

export function readForm(form) {
  const out = {};
  for (const el of form.elements) {
    if (!el.name || el.disabled || el.type === "file" || el.type === "submit" || el.type === "button") continue;
    if (el.type === "radio") { if (el.checked) out[el.name] = cast(el.value, el.dataset.type); continue; }
    if (el.type === "checkbox") { out[el.name] = el.checked; continue; }
    const v = el.value.trim();
    if (v !== "") out[el.name] = cast(v, el.dataset.type);   // empty -> omitted -> server default
  }
  return out;
}

export function setForm(form, values) {
  for (const [name, value] of Object.entries(values)) {
    const els = $$(`[name="${CSS.escape(name)}"]`, form);
    for (const el of els) {
      if (el.type === "radio") el.checked = String(el.value) === String(value);
      else if (el.type === "checkbox") el.checked = !!value;
      else el.value = value;
      el.dispatchEvent(new Event("input", { bubbles: true }));
    }
  }
}

/** Show live values next to sliders and apply server-provided limits to their max. */
export function bindRanges(form) {
  for (const r of $$('input[type="range"]', form)) {
    const limit = r.dataset.limit && config[r.dataset.limit];
    if (limit) { r.max = String(limit); if (Number(r.value) > limit) r.value = String(limit); }
    const out = $(`#out-${CSS.escape(r.name)}`, form);
    const sync = () => { if (out) out.textContent = fmt.int(r.value); };
    r.addEventListener("input", sync);
    sync();
  }
}

function validate(form) {
  let ok = true;
  for (const el of $$('input[type="number"]', form)) {
    const err = $(`#err-${CSS.escape(el.name)}`, form);
    el.classList.remove("invalid");
    if (err) err.hidden = true;
    if (el.disabled || el.closest("[hidden]")) continue;
    if (el.value.trim() !== "" && el.checkValidity()) continue;
    if (el.value.trim() === "" && !el.required) continue;
    ok = false;
    el.classList.add("invalid");
    if (err) { err.textContent = `Enter a number from ${el.min} to ${el.max}.`; err.hidden = false; }
  }
  return ok;
}

export class Lab {
  /**
   * @param {object} o
   * @param {HTMLFormElement} o.form  @param {HTMLElement} o.results  @param {HTMLElement} o.errorSlot
   * @param {string} o.endpoint  @param {string|null} o.demoId  @param {object} o.defaults
   * @param {(data, meta, warnings) => void} o.render  @param {() => (File|null)} [o.getFile]
   * @param {(params) => (string|null)} [o.checkParams]  extra client-side validation; return an error message
   * @param {string} o.label  e.g. "PCA"
   */
  constructor(o) {
    Object.assign(this, o);
    this.runBtn = $("#run-btn", this.form);
    this.runLabel = this.runBtn.textContent.trim() || "Run analysis";   // keep each page's own wording ("Compare", ...)
    this.resetBtn = $("#reset-btn", this.form);
    this.busy = false;
    this.veil = h("div", { class: "loading-veil", hidden: true }, h("div", { class: "loading-card", role: "status" }, h("div", { class: "spinner" }), h("span", { text: "Working…" })));
    this.results.append(this.veil);
    bindRanges(this.form);
    setForm(this.form, this.defaults);
    this.form.addEventListener("submit", (e) => { e.preventDefault(); this.run(); });
    this.resetBtn?.addEventListener("click", () => this.reset());
    this.form.addEventListener("input", (e) => { if (e.target.classList?.contains("invalid")) e.target.classList.remove("invalid"); });
  }

  params() { const p = readForm(this.form); return this.transformParams ? this.transformParams(p) : p; }

  setBusy(on, text) {
    this.busy = on;
    this.runBtn.disabled = on;
    clear(this.runBtn).append(...(on ? [h("span", { class: "spinner" }), "Running…"] : [icon("play"), this.runLabel]));
    this.results.classList.toggle("loading", on);
    this.veil.hidden = !on;
    if (text) $("span", this.veil).textContent = text;
  }

  showError(err) {
    clear(this.errorSlot).append(errorNotice(err, { onRetry: err.code === "busy" || err.code === "rate_limited" || err.code === "network_error" ? () => this.run() : null }));
    if (err.field) $(`[name="${CSS.escape(err.field)}"]`, this.form)?.classList.add("invalid");
  }

  async showDemo() {
    if (!this.demoId) return;
    this.setBusy(true, "Loading the precomputed demo…");
    try {
      const res = await apiGet(`/api/demo/${this.demoId}`);
      clear(this.errorSlot);
      this.render(res.data, res.metadata, []);
    } catch (err) {
      this.showError(err);
    } finally {
      this.setBusy(false);
    }
  }

  async run() {
    if (this.busy) return;
    clear(this.errorSlot);
    if (!validate(this.form)) return toast("Some settings are out of range. Fix the highlighted fields and run again.", "warn");
    const params = this.params();
    const problem = this.checkParams?.(params);
    if (problem) { this.showError(new Error(problem)); return toast(problem, "warn"); }
    let file = null;
    if (this.getFile) {
      file = this.getFile();
      if (!file) { const m = "Choose a CSV file first."; this.showError(new Error(m)); return toast(m, "warn"); }
    }
    this.setBusy(true, `Running ${this.label}${params.sample_size ? ` on up to ${fmt.int(params.sample_size)} samples` : ""}…`);
    try {
      const res = await labRequest(this.endpoint, params, file);
      this.render(res.data, res.metadata, res.warnings);
      res.warnings.forEach((w) => toast(w, "warn"));
      toast(`${this.label} finished in ${fmt.sec(res.data.timing?.total_seconds)}${res.metadata.cache_hit ? " (cached identical run)" : ""}.`, "success");
    } catch (err) {
      this.showError(err);
      toast(err.message, "error");
    } finally {
      this.setBusy(false);
    }
  }

  reset() {
    setForm(this.form, this.defaults);
    $$(".invalid", this.form).forEach((el) => el.classList.remove("invalid"));
    $$(".err", this.form).forEach((el) => { el.hidden = true; });
    clear(this.errorSlot);
    this.form.dispatchEvent(new Event("change", { bubbles: true }));
    toast("Parameters reset to their defaults.", "info");
    this.showDemo();
  }
}

/** Datasets metadata (feature counts etc.) used to hint valid ranges. Cached per page. */
let datasetCache = null;
export async function datasetInfo() {
  if (!datasetCache) datasetCache = (await apiGet("/api/datasets")).data.datasets;
  return datasetCache;
}
