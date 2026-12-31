/** Smooth moves between pages, using the browser's own view transitions. Without them, changes are instant. */
const calm = matchMedia("(prefers-reduced-motion: reduce)");
export const reduced = () => calm.matches;
let pending = null, latest = null;

/** Apply a change and animate from the old screen to the new one. Changes made together share one animation. */
export function swap(change, kind = "page") {
  if (!document.startViewTransition || reduced() || document.hidden) { change(); return; }
  if (pending) { pending.push(change); return; }
  const changes = pending = [change], root = document.documentElement;
  root.dataset.move = kind;
  const transition = latest = document.startViewTransition(async () => {
    pending = null;
    changes.forEach((apply) => apply());
    await new Promise((done) => { setTimeout(done); }); // lets the new screen render before it is captured
  });
  transition.ready.catch(() => {}); // skipped by a newer move: the change itself still happens
  transition.finished.catch(() => {}).then(() => { if (latest === transition) delete root.dataset.move; });
}

const ORDER = ["chat", "memory", "tasks", "tune", "settings"];
export function moveKind(from, to) {
  if (from.view === "home") return "enter";
  if (to.view === "home") return "leave";
  if (from.view === to.view) return "section";
  return ORDER.indexOf(to.view) > ORDER.indexOf(from.view) ? "forward" : "back";
}
