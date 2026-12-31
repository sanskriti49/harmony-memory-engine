// Runs before first paint so saved looks never flash.
(() => {
  try {
    const root = document.documentElement.dataset, theme = localStorage.getItem("harmony.theme");
    if (theme === "light" || theme === "dark") root.theme = theme;
    Object.assign(root, JSON.parse(localStorage.getItem("harmony.look")) || {});
  } catch { /* storage unavailable: use the defaults */ }
})();
