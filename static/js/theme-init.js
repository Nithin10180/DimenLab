/* Runs synchronously in <head> (before first paint) so the saved theme never flashes.
   External file because the Content-Security-Policy forbids inline scripts. */
(function () {
  var theme = "dark"; // dark is the default, independent of the OS setting
  try {
    var saved = localStorage.getItem("dimenlab-theme");
    if (saved === "light" || saved === "dark") theme = saved;
  } catch (e) { /* storage blocked: fall back to dark */ }
  document.documentElement.setAttribute("data-theme", theme);
})();
