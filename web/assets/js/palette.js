import { html, useEffect, useLayoutEffect, useMemo, useRef, useState, Icon, cx, dayLabel, isoDay, kindOf, readable } from "./lib.js";
import { api } from "./api.js";
import { PAGES } from "./sidebar.js";
import { SECTIONS } from "./settings.js";
import { Dot } from "./ui.js";

const words = (text) => text.toLowerCase().split(/\s+/).filter(Boolean);

/** One box for everything: go somewhere, run a command, or find a memory, task or past chat. */
export function Palette({ app, onClose }) {
  const [query, setQuery] = useState(""), [at, setAt] = useState(0), [found, setFound] = useState([]);
  const dialog = useRef(), list = useRef();
  useLayoutEffect(() => { dialog.current.showModal(); }, []);
  const q = query.trim();
  useEffect(() => {
    setAt(0);
    if (q.length < 2) { setFound([]); return undefined; }
    let live = true;
    const timer = setTimeout(() => api.threads(app.user.id, q).then((r) => live && setFound(r)).catch(() => {}), 140);
    return () => { live = false; clearTimeout(timer); };
  }, [q]);

  const groups = useMemo(() => {
    const commands = [
      { label: "New chat", icon: "plus", run: app.startChat },
      { label: "New private chat", icon: "lock", hint: "Memory off", run: () => app.startChat(true) },
      ...app.commands.map((c) => ({ label: c.label, icon: c.mine ? "bolt" : "chat", hint: c.mine ? "Shortcut" : "", run: () => app.runPrompt(c.prompt) })),
      ...Object.entries(PAGES).map(([id, p]) => ({ label: p.label, icon: id, hint: p.about, run: () => app.go(id) })),
      { label: "Use your own API key", icon: "chip", hint: "Any model", run: () => app.go("settings/model") },
      ...(app.account ? [{ label: "Sign out", icon: "leave", run: app.signOut }]
        : app.accounts ? [{ label: "Sign in", icon: "lock", run: () => app.openAccount("in") }, { label: "Create an account", icon: "user", hint: "Keep your memories", run: () => app.openAccount("up") }] : []),
      { label: "Home page", icon: "memory", hint: "What Harmony is", run: () => app.go("home") },
      { label: app.collapsed ? "Expand sidebar" : "Collapse sidebar", icon: "sidebar", hint: "Ctrl B", run: app.toggleSidebar },
      { label: app.dark ? "Light theme" : "Dark theme", icon: app.dark ? "sun" : "moon", run: app.flipTheme },
      ...Object.entries(SECTIONS).map(([id, s]) => ({ label: s.label, icon: "settings", hint: "Settings", more: s.about, run: () => app.go(`settings/${id}`) })),
    ];
    const wanted = words(q), fits = (text) => { const t = text.toLowerCase(); return wanted.every((w) => t.includes(w)); };
    if (!q) return [["", commands.slice(0, 9)], ["Recent chats", app.threads.slice(0, 4).map((t) => ({ label: t.title, icon: "chat", run: () => app.openThread(t.thread_id) }))]];
    return [
      ["Commands", commands.filter((c) => fits(`${c.label} ${c.hint || ""} ${c.more || ""}`)).slice(0, 6)],
      ["Memories", app.map.memories.filter((m) => fits(m.value)).slice(0, 5).map((m) => ({ label: readable(m.value), dot: m.kind, hint: kindOf(m.kind).one, run: () => app.openMemory(m.memory_id) }))],
      ["Tasks", app.tasks.filter((t) => t.status === "open" && fits(t.title)).slice(0, 5).map((t) => ({ label: t.title, icon: "tasks", hint: t.due_on ? dayLabel(t.due_on) : "", run: () => app.go("tasks") }))],
      ["Chats", found.slice(0, 5).map((t) => ({ label: t.title, icon: "chat", hint: t.excerpt && t.excerpt !== t.title ? t.excerpt : "", run: () => app.openThread(t.thread_id) }))],
      ["", [
        { label: `Ask: ${q}`, icon: "send", run: () => app.ask(q) },
        { label: `Add task: ${q}`, icon: "check", run: () => app.act(() => api.addTask(app.user.id, { title: q, today: isoDay() }), "Task added", "tasks") },
      ]],
    ];
  }, [q, found, app]);
  const flat = groups.flatMap(([, items]) => items);
  const pick = (item) => { if (item) { dialog.current.close(); item.run(); } };
  const move = (step) => { const next = (at + step + flat.length) % flat.length; setAt(next); list.current.querySelectorAll("[role=option]")[next]?.scrollIntoView({ block: "nearest" }); };
  const key = (e) => {
    if (e.key === "ArrowDown") { e.preventDefault(); move(1); }
    else if (e.key === "ArrowUp") { e.preventDefault(); move(-1); }
    else if (e.key === "Enter" && !e.isComposing) { e.preventDefault(); pick(flat[at]); }
  };
  let index = -1;
  return html`<dialog ref=${dialog} class="palette" aria-label="Search and commands" onClose=${onClose} onClick=${(e) => e.target === dialog.current && dialog.current.close()}>
    <div class="palette-box"><label class="palette-input"><${Icon} name="search" /><input id="palette" autofocus autocomplete="off" role="combobox" aria-expanded="true" aria-controls="palette-list" aria-activedescendant=${`palette-${at}`} aria-label="Search or run a command"
      placeholder="Search memories, tasks and chats, or run a command" value=${query} onInput=${(e) => setQuery(e.target.value)} onKeyDown=${key} /></label>
    <div id="palette-list" role="listbox" class="palette-list" ref=${list}>${groups.filter(([, items]) => items.length).map(([name, items]) => html`<div role="group" aria-label=${name || "Actions"} key=${name || items[0].label}>${name && html`<h2>${name}</h2>`}
      ${items.map((item) => { index += 1; const i = index; return html`<button type="button" role="option" id=${`palette-${i}`} tabindex="-1" aria-selected=${i === at} class=${cx(i === at && "is-on")} onPointerMove=${() => i !== at && setAt(i)} onClick=${() => pick(item)}>
        ${item.dot ? html`<${Dot} kind=${item.dot} />` : html`<${Icon} name=${item.icon} size=${18} />`}<span>${item.label}</span>${item.hint && html`<small>${item.hint}</small>`}</button>`; })}</div>`)}</div></div>
  </dialog>`;
}
