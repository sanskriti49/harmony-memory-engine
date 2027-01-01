export * from "../vendor/preact-htm.mjs";
import { html } from "../vendor/preact-htm.mjs";

export const KINDS = {
  fact: { label: "About you", one: "About you", slot: 1 },
  preference: { label: "Preferences", one: "Preference", slot: 2 },
  communication_preference: { label: "Reply style", one: "Reply style", slot: 3 },
  project: { label: "Projects", one: "Project", slot: 4 },
  goal: { label: "Goals", one: "Goal", slot: 5 },
  event: { label: "Dates", one: "Date", slot: 6 },
  relationship: { label: "People and pets", one: "People and pets", slot: 7 },
  other: { label: "Other", one: "Other", slot: 8 },
};
export const kindOf = (kind) => KINDS[kind] || KINDS.other;
export const kindColor = (kind) => `var(--kind-${kindOf(kind).slot})`;

export const cx = (...names) => names.filter(Boolean).join(" ");
export const plural = (n, one, many = `${one}s`) => `${n} ${n === 1 ? one : many}`;

/** Models often write "The user lives in…"; people read it better without the preamble. */
export const readable = (value) => {
  const text = String(value || "").replace(/^the user(?:['’]s)?\s+/i, "");
  return text.charAt(0).toUpperCase() + text.slice(1);
};

/** The name someone has asked to be called, from their memories. */
export const nameIn = (memories) => memories.find((m) => m.key === "identity.name")?.value.match(/\b(?:is|by|called)\s+(.+?)\.?$/i)?.[1] || "";

export const isoDay = (d = new Date()) =>
  `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`;
export const parseDay = (iso) => { const [y, m, d] = iso.split("-").map(Number); return new Date(y, m - 1, d); };
export const daysFromToday = (iso) => Math.round((parseDay(iso) - parseDay(isoDay())) / 864e5);

export function dayLabel(iso) {
  const n = daysFromToday(iso);
  if (n === 0) return "Today";
  if (n === 1) return "Tomorrow";
  if (n === -1) return "Yesterday";
  const d = parseDay(iso);
  if (n > 1 && n < 7) return d.toLocaleDateString(undefined, { weekday: "long" });
  const year = d.getFullYear() === new Date().getFullYear() ? undefined : "numeric";
  return d.toLocaleDateString(undefined, { day: "numeric", month: "short", year });
}

export const REPEATS = { daily: "Every day", weekdays: "Weekdays", weekly: "Every week", fortnightly: "Every 2 weeks", monthly: "Every month" };

/** Memories expire at the end of their day, stored as the following midnight UTC. */
export const lastDay = (expiresAt) => new Date(new Date(expiresAt).getTime() - 864e5).toISOString().slice(0, 10);

export function ago(iso) {
  const minutes = Math.round((Date.now() - new Date(iso)) / 6e4);
  if (minutes < 1) return "just now";
  if (minutes < 60) return `${minutes} min ago`;
  if (minutes < 1440) return plural(Math.round(minutes / 60), "hour") + " ago";
  if (minutes < 43200) return plural(Math.round(minutes / 1440), "day") + " ago";
  return new Date(iso).toLocaleDateString(undefined, { day: "numeric", month: "short", year: "numeric" });
}

const store = {
  get(key, fallback = null) { try { return JSON.parse(localStorage.getItem(`harmony.${key}`)) ?? fallback; } catch { return fallback; } },
  set(key, value) { try { localStorage.setItem(`harmony.${key}`, JSON.stringify(value)); } catch { /* private mode */ } },
  drop(...keys) { try { keys.forEach((key) => localStorage.removeItem(`harmony.${key}`)); } catch { /* private mode */ } },
};
export { store };

const PATHS = {
  chat: "M4 5h16v11H9l-5 4z",
  memory: "M12 3a9 9 0 1 0 0 18 9 9 0 0 0 0-18M5.500 6l13 12M19.500 8 5 16.500",
  tasks: "M4 6.500l1.500 1.500L8 5M4 13.500 5.500 15 8 12M11 6.500h9M11 13.500h9M11 19.500h6",
  tune: "M6 4v7M6 15v5M12 4v3M12 11v9M18 4v9M18 17v3M3.500 13h5M9.500 9h5M15.500 15h5",
  plus: "M12 5v14M5 12h14",
  send: "M12 19V5M5.500 11.500 12 5l6.500 6.500",
  close: "M6 6l12 12M18 6 6 18",
  menu: "M4 8h16M4 16h16",
  sidebar: "M4 5h16v14H4zM10 5v14",
  more: "M6 12h.01M12 12h.01M18 12h.01",
  pin: "M9 4h6l-1 6 3 3H7l3-3zM12 13v7",
  up: "M6 14.500l6-6 6 6",
  down: "M6 9.500l6 6 6-6",
  user: "M12 4a4 4 0 1 0 0 8 4 4 0 0 0 0-8M4.500 20c1-4 4-5.500 7.500-5.500s6.500 1.500 7.500 5.500",
  sun: "M12 8a4 4 0 1 0 0 8 4 4 0 0 0 0-8M12 3v1.500M12 19.500V21M3 12h1.500M19.500 12H21M5.600 5.600l1 1M17.400 17.400l1 1M5.600 18.400l1-1M17.400 6.600l1-1",
  moon: "M20 14.500A8.500 8.500 0 0 1 9.500 4a8.500 8.500 0 1 0 10.500 10.500z",
  bolt: "M13 3 5 14h6l-1 7 8-11h-6z",
  chip: "M7 7h10v10H7zM10 3v4M14 3v4M10 17v4M14 17v4M3 10h4M3 14h4M17 10h4M17 14h4",
  repeat: "M5 11V9a3 3 0 0 1 3-3h11M16 3l3 3-3 3M19 13v2a3 3 0 0 1-3 3H5M8 21l-3-3 3-3",
  calc: "M6 3h12v18H6zM9 7h6M9 12h.01M12 12h.01M15 12h.01M9 16.500h.01M12 16.500h.01M15 16.500h.01",
  calendar: "M4 6h16v14H4zM4 10h16M8 3v4M16 3v4",
  stop: "M7 7h10v10H7z",
  trash: "M5 7h14M10 7V4h4v3M7 7l1 13h8l1-13",
  edit: "M4 20l1-4L16 5l3 3L8 19z",
  check: "M5 12.500l4.500 4.500L19 7",
  copy: "M9 9h11v11H9zM5 15H4V4h11v1",
  leave: "M14 4H5v16h9M10 12h10M16.500 8.500 20 12l-3.500 3.500",
  lock: "M6 11h12v9H6zM8.500 11V8a3.500 3.500 0 0 1 7 0v3",
  panel: "M4 5h16v14H4zM15 5v14",
  settings: "M12 9a3 3 0 1 0 0 6 3 3 0 0 0 0-6M12 3v2.500M12 18.500V21M3 12h2.500M18.500 12H21M5.600 5.600l1.800 1.800M16.600 16.600l1.800 1.800M5.600 18.400l1.800-1.800M16.600 7.400l1.800-1.800",
  search: "M11 5a6 6 0 1 0 0 12 6 6 0 0 0 0-12M15.500 15.500 20 20",
  bell: "M6 17V11a6 6 0 0 1 12 0v6l1.500 1.500h-15zM10 21h4",
  clock: "M12 4a8 8 0 1 0 0 16 8 8 0 0 0 0-16M12 8v4.500l3 2",
  link: "M9.500 14.500l5-5M8 11l-2 2a3.500 3.500 0 0 0 5 5l2-2M16 13l2-2a3.500 3.500 0 0 0-5-5l-2 2",
  download: "M12 4v11M7 10.500l5 5 5-5M5 20h14",
};
export const Icon = ({ name, size = 20 }) => html`<svg class="icon" width=${size} height=${size} viewBox="0 0 24 24" aria-hidden="true"><path d=${PATHS[name]} /></svg>`;
