/* Runs synchronously in <head> (before first paint) so the saved theme never flashes.
   External file because the Content-Security-Policy forbids inline scripts. */
(function () {
  var theme = "light"; // clean light editorial is the default
  try {
    var saved = localStorage.getItem("dimenlab-theme");
    if (saved === "light" || saved === "dark") theme = saved;
  } catch (e) { /* storage blocked: fall back to light */ }
  document.documentElement.setAttribute("data-theme", theme);
})();
