// Runs before first paint so a saved theme never flashes.
(() => {
  try {
    const theme = localStorage.getItem("harmony.theme");
    if (theme === "light" || theme === "dark") document.documentElement.dataset.theme = theme;
  } catch { /* storage unavailable: follow the system */ }
})();
