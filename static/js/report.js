// Printable report: buttons only (the CSP forbids inline handlers).
document.getElementById("print-btn")?.addEventListener("click", () => window.print());
document.getElementById("close-btn")?.addEventListener("click", () => window.close());
