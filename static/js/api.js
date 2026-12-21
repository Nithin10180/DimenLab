/* Same-origin API client. Every endpoint returns the envelope
   {success, data, metadata, warnings, error}; this module turns failures into ApiClientError. */

export class ApiClientError extends Error {
  constructor(message, { code = "client_error", status = 0, field = null, details = null, retryAfter = null } = {}) {
    super(message);
    this.name = "ApiClientError";
    this.code = code;
    this.status = status;
    this.field = field;
    this.details = details;
    this.retryAfter = retryAfter;
  }
}

async function request(url, init = {}, timeoutMs = 150000) {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), timeoutMs);
  let resp;
  try {
    resp = await fetch(url, { ...init, signal: ctrl.signal, credentials: "same-origin" });
  } catch (err) {
    if (err && err.name === "AbortError") {
      throw new ApiClientError("The request took too long and was cancelled. Try a smaller sample size or fewer iterations.", { code: "timeout" });
    }
    throw new ApiClientError("Cannot reach the server. Check your connection and try again.", { code: "network_error" });
  } finally {
    clearTimeout(timer);
  }
  let body = null;
  try { body = await resp.json(); } catch { /* not JSON (e.g. a proxy error page) */ }
  if (resp.ok && body && body.success) return body;
  const e = body && body.error;
  throw new ApiClientError(e?.message || `The server returned HTTP ${resp.status}.`, {
    code: e?.code || `http_${resp.status}`, status: resp.status, field: e?.field ?? null, details: e?.details ?? null,
    retryAfter: Number(resp.headers.get("Retry-After")) || null,
  });
}

export function apiGet(path, params) {
  const qs = params ? "?" + new URLSearchParams(Object.entries(params).filter(([, v]) => v !== undefined && v !== null && v !== "")).toString() : "";
  return request(path + qs, { headers: { Accept: "application/json" } });
}

export function apiPost(path, payload) {
  if (payload instanceof FormData) return request(path, { method: "POST", body: payload });
  return request(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) });
}

/** POST params (JSON) and optionally a CSV file as multipart/form-data. */
export function labRequest(path, params, file) {
  if (!file) return apiPost(path, params);
  const fd = new FormData();
  fd.append("params", JSON.stringify(params));
  fd.append("file", file, file.name);
  return apiPost(path, fd);
}

/** Drop heavy, export-irrelevant fields before sending a result back to the server. */
export function slimResult(result, { forReport = false } = {}) {
  const copy = { ...result };
  delete copy.loadings;
  delete copy.spectrum;
  if (forReport) {
    delete copy.points;
    if (copy.images && (copy.algorithm === "image_compression")) {
      const kept = {};
      for (const k of ["original_display", "model_input", "reconstruction", "error_heatmap"]) {
        if (typeof copy.images[k] === "string" && copy.images[k].length <= 900000) kept[k] = copy.images[k];
      }
      copy.images = kept;
    } else {
      delete copy.images;
    }
    if (copy.algorithm === "target_file_size") {
      delete copy.download_data_uri;
      if (typeof copy.preview_data_uri === "string" && copy.preview_data_uri.length > 900000) {
        delete copy.preview_data_uri;
      }
    }
    if (copy.methods) {
      copy.methods = Object.fromEntries(Object.entries(copy.methods).map(([k, v]) => [k, { ...v, coords: undefined }]));
    }
    if (copy.shared) copy.shared = { ...copy.shared, ids: undefined, labels: undefined };
  } else {
    delete copy.images;
    delete copy.download_data_uri;
    delete copy.preview_data_uri;
  }
  return copy;
}

/** POST an image FormData or JSON body to any /api/images/* endpoint. */
export function imageStudioRequest(path, payload) {
  return apiPost(path, payload);
}

export function saveBlob(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 4000);
}

export function dataUriToBlob(uri) {
  const [head, b64] = uri.split(",");
  const mime = /data:([^;]+)/.exec(head)?.[1] || "application/octet-stream";
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return new Blob([bytes], { type: mime });
}

/** Ask the server to build an export (CSV/JSON) from a result object and save it. */
export async function downloadExport(kind, result) {
  let resp;
  try {
    resp = await fetch(`/api/export/${kind}`, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ result: slimResult(result) }),
    });
  } catch {
    throw new ApiClientError("Cannot reach the server to build the export.", { code: "network_error" });
  }
  if (!resp.ok) {
    let msg = `Export failed (HTTP ${resp.status}).`;
    try { msg = (await resp.json()).error?.message || msg; } catch { /* keep default */ }
    throw new ApiClientError(msg, { status: resp.status });
  }
  const name = /filename="([^"]+)"/.exec(resp.headers.get("Content-Disposition") || "")?.[1] || `dimenlab_${kind}`;
  saveBlob(await resp.blob(), name);
  return name;
}

/** Stream all K transformed PCA components as CSV (no large JSON echo from the browser). */
export async function downloadFullPcaCsv(params, file = null) {
  let init;
  if (file) {
    const fd = new FormData();
    fd.append("params", JSON.stringify(params));
    fd.append("file", file, file.name);
    init = { method: "POST", body: fd };
  } else {
    init = { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(params) };
  }
  let resp;
  try {
    resp = await fetch("/api/export/pca_full_csv", init);
  } catch {
    throw new ApiClientError("Cannot reach the server to build the full PCA export.", { code: "network_error" });
  }
  if (!resp.ok) {
    let msg = `Export failed (HTTP ${resp.status}).`;
    try { msg = (await resp.json()).error?.message || msg; } catch { /* keep default */ }
    throw new ApiClientError(msg, { status: resp.status });
  }
  const name = /filename="([^"]+)"/.exec(resp.headers.get("Content-Disposition") || "")?.[1] || "dimenlab_pca_full.csv";
  saveBlob(await resp.blob(), name);
  return name;
}

/** Download a binary .npz compressed image representation (SVD factors or Fashion PCA coefficients). */
export async function downloadCompressedNpz(formDataOrJson, isFormData = false) {
  const init = isFormData
    ? { method: "POST", body: formDataOrJson }
    : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(formDataOrJson) };
  let resp;
  try {
    resp = await fetch("/api/images/compress/export-npz", init);
  } catch {
    throw new ApiClientError("Cannot reach the server to build the compressed archive.", { code: "network_error" });
  }
  if (!resp.ok) {
    let msg = `Download failed (HTTP ${resp.status}).`;
    try { msg = (await resp.json()).error?.message || msg; } catch { /* keep default */ }
    throw new ApiClientError(msg, { status: resp.status });
  }
  const name = /filename="([^"]+)"/.exec(resp.headers.get("Content-Disposition") || "")?.[1] || "dimenlab_compressed.npz";
  saveBlob(await resp.blob(), name);
  return name;
}

/** Open the printable report in a new tab by posting the (slimmed) result as a form. */
export function openReport(result) {
  const form = document.createElement("form");
  form.method = "POST";
  form.action = "/api/export/report";
  form.target = "_blank";
  form.rel = "noopener";
  const input = document.createElement("input");
  input.type = "hidden";
  input.name = "payload";
  input.value = JSON.stringify(slimResult(result, { forReport: true }));
  form.append(input);
  document.body.append(form);
  form.submit();
  form.remove();
}
