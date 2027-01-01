import { html, useState, Icon, cx, dayLabel, daysFromToday, isoDay, store } from "./lib.js";
import { api } from "./api.js";
import { whenDue } from "./reminders.js";
import { Brand } from "./logo.js";
import { Button, Confirm, IconButton, Menu } from "./ui.js";

export const PAGES = {
  chat: { label: "Chat", about: "Talk, ask and plan" },
  memory: { label: "Memory", about: "Everything Harmony knows" },
  tasks: { label: "Tasks", about: "To-dos and dates" },
  tune: { label: "Tune-up", about: "Suggested clean-ups" },
};
const WIDTH = { min: 216, max: 380, normal: 264 };
const clamp = (n) => Math.min(WIDTH.max, Math.max(WIDTH.min, Math.round(n)));

function Resizer({ width, setWidth }) {
  const drag = (e) => {
    e.preventDefault();
    const handle = e.currentTarget;
    handle.setPointerCapture(e.pointerId);
    const move = (ev) => setWidth(clamp(ev.clientX / (handle.currentCSSZoom || 1)));
    const stop = () => { handle.removeEventListener("pointermove", move); };
    handle.addEventListener("pointermove", move);
    handle.addEventListener("pointerup", stop, { once: true });
    handle.addEventListener("pointercancel", stop, { once: true });
  };
  const key = (e) => { const step = { ArrowLeft: -16, ArrowRight: 16 }[e.key]; if (step) { e.preventDefault(); setWidth(clamp(width + step)); } };
  return html`<div class="resizer" role="separator" aria-orientation="vertical" aria-label="Sidebar width" tabindex="0" title="Drag to resize. Double-click to reset."
    aria-valuemin=${WIDTH.min} aria-valuemax=${WIDTH.max} aria-valuenow=${width} onPointerDown=${drag} onKeyDown=${key} onDblClick=${() => setWidth(WIDTH.normal)}></div>`;
}

function UpNext({ app }) {
  const due = app.tasks.filter((t) => t.status === "open" && t.due_on && daysFromToday(t.due_on) <= 7).slice(0, 3);
  if (!due.length) return null;
  return html`<section class="side-group"><h2>Up next</h2><ul>${due.map((t) => html`<li key=${t.task_id} class="next-task">
    <button type="button" class="tick" aria-label=${`Finish: ${t.title}`} title="Finish" onClick=${() => app.finishTask(t)}></button>
    <button type="button" class="next-title" onClick=${() => app.go("tasks")}><span>${t.title}</span><small class=${cx(daysFromToday(t.due_on) < 0 && "is-late")}>${daysFromToday(t.due_on) < 0 ? "Was due " : ""}${whenDue(t)}</small></button>
  </li>`)}</ul></section>`;
}

function ChatRow({ app, thread, active }) {
  const [renaming, setRenaming] = useState(false), [title, setTitle] = useState(""), [deleting, setDeleting] = useState(false);
  const edit = (changes) => app.act(() => api.labelThread(app.user.id, thread.thread_id, changes), null, "threads");
  const finish = (keep) => { setRenaming(false); if (keep && title.trim() !== thread.title) edit({ title: title.trim() }); };
  if (renaming) return html`<li><input class="rename" aria-label="Chat name" maxlength="80" value=${title} ref=${(el) => { if (el && document.activeElement !== el) { el.focus(); el.select(); } }}
    onInput=${(e) => setTitle(e.target.value)} onBlur=${() => finish(true)} onKeyDown=${(e) => { if (e.key === "Enter") finish(true); if (e.key === "Escape") finish(false); }} /></li>`;
  return html`<li class=${cx("chat-row", active && "is-on")}>
    <button type="button" class="chat-open" aria-current=${active ? "true" : undefined} title=${thread.title} onClick=${() => app.openThread(thread.thread_id)}>${thread.guest && html`<${Icon} name="lock" size=${14} />`}<span>${thread.title}</span></button>
    <${Menu} label=${`Options for ${thread.title}`} icon="more" class="row-menu" items=${[
      { label: thread.pinned ? "Unpin" : "Pin", icon: "pin", run: () => edit({ pinned: !thread.pinned }) },
      { label: "Rename", icon: "edit", run: () => { setTitle(thread.title); setRenaming(true); } },
      { label: "Delete", icon: "trash", danger: true, run: () => setDeleting(true) },
    ]} />
    ${deleting && html`<${Confirm} title="Delete this chat?" action="Delete chat" body="The conversation will be gone for good. Anything learned from it stays in Memory."
      onConfirm=${() => app.deleteThread(thread.thread_id)} onClose=${() => setDeleting(false)} />`}
  </li>`;
}

function Chats({ app }) {
  const day = (t) => isoDay(new Date(t.updated_at)), today = isoDay(), yesterday = isoDay(new Date(Date.now() - 864e5));
  const rest = app.threads.filter((t) => !t.pinned);
  const groups = [["Pinned", app.threads.filter((t) => t.pinned)], ["Today", rest.filter((t) => day(t) === today)],
    ["Yesterday", rest.filter((t) => day(t) === yesterday)], ["Earlier", rest.filter((t) => day(t) < yesterday)]];
  const lists = groups.filter(([, list]) => list.length).map(([name, list]) => html`<section key=${name} class="side-group"><h2>${name}</h2><ul>${list.map((t) => html`<${ChatRow} key=${t.thread_id} app=${app} thread=${t} active=${app.view === "chat" && app.chat.threadId === t.thread_id} />`)}</ul></section>`);
  return html`${lists}${app.moreChats && html`<button type="button" class="text-btn side-more" onClick=${app.moreChats}>Show older chats</button>`}
    ${app.ready && app.canSaveChats && !app.prefs.save_chats && app.threads.length > 0 && html`<p class="side-note">Chats clear when the server restarts. <a href="#settings/profile">Save them</a></p>`}`;
}

export function Sidebar({ app }) {
  const { prefs, collapsed } = app;
  const [width, setWidthState] = useState(() => clamp(store.get("sidebar.width", WIDTH.normal)));
  const setWidth = (w) => { setWidthState(w); store.set("sidebar.width", w); };
  const counts = { memory: app.map.memories.length, tasks: app.tasks.filter((t) => t.status === "open").length,
    tune: (app.tune?.suggestions.length || 0) + (app.tune?.waiting.length || 0) };
  const pages = prefs.nav_order.filter((id) => !prefs.nav_hidden.includes(id));
  const under = app.accounts && !app.account ? "Not saved. Sign in to keep it" : app.account && app.account.username !== app.displayName ? `Signed in as ${app.account.username}` : "";
  const others = app.profiles.filter((p) => p !== app.user.name);
  return html`<nav class="sidebar" aria-label="Main" style=${{ "--side-width": `${width}px` }}>
    <div class="side-head"><a class="brand" href="#home" aria-label="Home page"><${Brand} name=${prefs.assistant_name} /></a>
      <${IconButton} icon=${app.dark ? "sun" : "moon"} class="theme" label=${app.dark ? "Light theme" : "Dark theme"} onClick=${app.flipTheme} />
      <${IconButton} icon="sidebar" class="collapse" label=${collapsed ? "Expand sidebar (Ctrl B)" : "Collapse sidebar (Ctrl B)"} aria-expanded=${!collapsed} onClick=${app.toggleSidebar} /></div>
    <div class="side-actions"><${Button} kind="primary" icon="plus" class="new-chat" title="New chat" onClick=${app.startChat}><span class="side-label">New chat</span><//>
      <${IconButton} icon="search" label="Search and commands (Ctrl K)" onClick=${app.openPalette} /></div>
    <ul class="nav">${pages.map((id) => html`<li key=${id}><a href=${`#${id}`} title=${collapsed ? PAGES[id].label : undefined} aria-current=${app.view === id ? "page" : undefined} onClick=${() => app.go(id)}>
      ${app.view === id && html`<span class="nav-pill"></span>`}<${Icon} name=${id} /><span class="side-label">${PAGES[id].label}</span>${counts[id] > 0 && html`<span class="count">${counts[id]}</span>`}</a></li>`)}</ul>
    <div class="side-scroll">${!collapsed && html`${prefs.show_up_next && html`<${UpNext} app=${app} />`}${prefs.show_chats && html`<${Chats} app=${app} />`}`}</div>
    <${Menu} label=${`${app.displayName}: profile and settings`} class="account" above items=${[
      ...(app.accounts && !app.account ? [{ label: "Create an account", icon: "user", run: () => app.openAccount("up") }, { label: "Sign in", icon: "lock", run: () => app.openAccount("in") }] : []),
      ...others.slice(0, 5).map((name) => ({ label: `Switch to ${name}`, icon: "user", run: () => app.switchUser(name) })),
      { label: "Customise", icon: "tune", run: () => app.go("settings/assistant") },
      { label: "Language model", icon: "chip", run: () => app.go("settings/model") },
      { label: "All settings", icon: "settings", run: () => app.go("settings") },
      ...(app.account ? [{ label: "Sign out", icon: "leave", run: app.signOut }] : []),
    ]}><span class="avatar" aria-hidden="true">${app.displayName.slice(0, 1).toUpperCase()}</span><span class="side-label account-name">${app.displayName}${under && html`<small>${under}</small>`}</span><//>
    ${!collapsed && html`<${Resizer} width=${width} setWidth=${setWidth} />`}
  </nav>`;
}
