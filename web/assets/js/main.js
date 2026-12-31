import { html, render, useCallback, useEffect, useMemo, useRef, useState, Icon, cx, plural, store } from "./lib.js";
import { api } from "./api.js";
import { ChatView, STEPS, TOOLS } from "./chat.js";
import { MemoryView } from "./memory.js";
import { TasksView } from "./tasks.js";
import { TuneView } from "./tune.js";
import { Settings, modelName } from "./settings.js";
import { Button, IconButton } from "./ui.js";

const VIEWS = { chat: ChatView, memory: MemoryView, tasks: TasksView, tune: TuneView };
const EMPTY_MAP = { memories: [], links: [] };
let nextId = 1;
const newChat = (guest = false) => ({ key: nextId++, threadId: null, messages: [], guest, saving: true, busy: false });
const userId = (name) => name.toLowerCase().normalize("NFKC").replace(/[^\p{L}\p{N}]+/gu, "-").replace(/^-|-$/g, "") || "me";
const readView = () => (VIEWS[location.hash.slice(1)] ? location.hash.slice(1) : "chat");

function App() {
  const [profiles, setProfiles] = useState(() => store.get("profiles", ["Me"]));
  const [user, setUser] = useState(() => { const name = store.get("profile", "Me"); return { name, id: userId(name) }; });
  const [view, setView] = useState(readView);
  const [map, setMap] = useState(EMPTY_MAP), [tasks, setTasks] = useState([]), [threads, setThreads] = useState([]);
  const [tune, setTune] = useState(null), [tuning, setTuning] = useState(false);
  const [model, setModel] = useState(null), [ready, setReady] = useState(false);
  const [chat, setChat] = useState(() => newChat());
  const [selected, setSelected] = useState(null), [draft, setDraft] = useState("");
  const [settings, setSettings] = useState(false), [menu, setMenu] = useState(false);
  const [notice, setNotice] = useState(null);
  const current = useRef(user.id), chatRef = useRef(chat), mapRef = useRef(map);
  current.current = user.id;
  chatRef.current = chat;
  mapRef.current = map;

  const toast = useCallback((text) => setNotice({ text, id: nextId++ }), []);
  useEffect(() => { if (!notice) return undefined; const t = setTimeout(() => setNotice(null), 4500); return () => clearTimeout(t); }, [notice]);
  useEffect(() => { const on = () => setView(readView()); addEventListener("hashchange", on); return () => removeEventListener("hashchange", on); }, []);
  const go = (to) => { location.hash = to; setView(to); setMenu(false); };

  // Replies for a profile the user has since left are dropped.
  const load = async (id, fetcher, apply) => { const data = await fetcher(id); if (current.current === id) apply(data); };
  const refresh = useCallback(async (what = "all") => {
    const id = current.current, jobs = [];
    if (what !== "tasks") jobs.push(load(id, api.map, setMap), load(id, api.threads, setThreads), load(id, api.tuneUp, setTune));
    if (what !== "memory") jobs.push(load(id, api.tasks, setTasks));
    try { await Promise.all(jobs); } catch (e) { toast(e.message); }
  }, []);
  const refreshTune = async () => { setTuning(true); try { await load(current.current, api.tuneUp, setTune); } catch (e) { toast(e.message); } setTuning(false); };

  useEffect(() => {
    setReady(false); setMap(EMPTY_MAP); setTasks([]); setThreads([]); setTune(null); setSelected(null); setChat(newChat());
    refresh().then(() => setReady(true));
  }, [user.id]);
  useEffect(() => { api.model().then(setModel).catch((e) => toast(e.message)); }, []);

  /** Run a change, refresh what it touched, and report the outcome. Resolves to the result, or null on failure. */
  const act = async (fn, done, what = "memory") => {
    try { const result = await fn(); await refresh(what); if (done) toast(done); return result ?? true; }
    catch (e) { toast(e.message); if (e.status === 404 || e.status === 409) refresh(what); return null; }
  };

  const patchMessage = (key, id, change) => setChat((c) => (c.key !== key ? c
    : { ...c, messages: c.messages.map((m) => (m.id === id ? { ...m, ...(typeof change === "function" ? change(m) : change) } : m)) }));

  const send = async (text, label = text) => {
    const { key, threadId, guest, busy } = chatRef.current;
    if (busy) return;
    const mine = { id: nextId++, role: "user", text: label }, bot = nextId++;
    setChat((c) => ({ ...c, busy: true, messages: [...c.messages, mine, { id: bot, role: "bot", pending: true }] }));
    const patch = (change) => patchMessage(key, bot, change);
    const fail = (message) => patch({ pending: false, failed: true, text: message, retry: () => {
      setChat((c) => ({ ...c, messages: c.messages.filter((m) => m.id !== bot && m.id !== mine.id) })); setTimeout(() => sendRef.current(text, label));
    } });
    let answered = false;
    try {
      await api.chat({ user_id: user.id, thread_id: threadId, message: text, guest }, (e) => {
        if (e.type === "step" && STEPS[e.name]) patch({ status: STEPS[e.name] });
        else if (e.type === "tool") patch((m) => ({ status: TOOLS[e.name] || m.status, tools: [...(m.tools || []).filter((t) => !(t.name === e.name && t.status === "running")), { name: e.name, status: e.status }] }));
        else if (e.type === "recalled") patch({ recalled: e.memories });
        else if (e.type === "error") fail(e.message);
        else if (e.type === "learned") patch({ learned: e });
        else if (e.type === "reply") {
          answered = true;
          const known = mapRef.current.memories;
          setChat((c) => {
            if (c.key !== key) return c;
            let messages = c.messages.map((m) => (m.id === bot ? { ...m, pending: false, text: e.reply || "", failed: e.status === "degraded", retry: () => sendRef.current(text, label), clarification: e.clarification,
              recalled: [...(m.recalled || []), ...e.memory_ids.filter((x) => !m.recalled?.some((r) => r.memory_id === x))
                .map((x) => known.find((k) => k.memory_id === x)).filter(Boolean).map((k) => ({ ...k, score: 0.5, reasons: ["looked_up"] }))] } : m));
            if (e.history_retired) {
              const index = messages.findIndex((m) => m.id === mine.id);
              if (index > 0) messages = [{ id: nextId++, role: "notice", text: "Earlier messages were cleared, so nothing forgotten can come back." }, ...messages.slice(index)];
            }
            return { ...c, threadId: e.thread_id, guest: e.guest, saving: e.saving_enabled, busy: false, messages };
          });
        }
      });
      if (!answered) patch((m) => (m.failed ? {} : { pending: false, failed: true, text: "The reply was cut off. Please try again." }));
    } catch (e) { if (!answered) fail(e.message); }
    setChat((c) => (c.key === key ? { ...c, busy: false } : c));
    refresh();
  };
  const sendRef = useRef(send);
  sendRef.current = send;

  const openThread = async (id) => {
    const owner = user.id;
    try {
      const t = await api.messages(owner, id);
      if (current.current !== owner) return;
      const visible = t.messages.filter((m) => m.content).map((m) => ({ id: nextId++, role: m.role === "user" ? "user" : "bot", text: m.content }));
      if (t.clarification) visible.push({ id: nextId++, role: "bot", text: t.clarification.question, clarification: t.clarification });
      setChat({ ...newChat(t.guest), threadId: id, saving: t.saving_enabled, messages: visible });
      go("chat");
    } catch (e) { toast(e.message); }
  };

  const app = {
    user, profiles, map, tasks, threads, tune, tuning, model, ready, chat, selected, draft,
    toast, go, act, refresh, refreshTune, send, setSelected, setDraft, setModel,
    setGuest: (guest) => setChat((c) => ({ ...c, guest })),
    startChat: () => { setChat(newChat()); go("chat"); },
    compose: (text) => { setDraft(text); go("chat"); },
    openMemory: (id) => { if (map.memories.some((m) => m.memory_id === id)) { setSelected(id); go("memory"); } else toast("That memory has been forgotten."); },
    forget: (id) => act(() => api.forget(user.id, id), "Forgotten").then((ok) => { if (ok) setChat((c) => (c.guest ? c : newChat())); return ok; }),
    undoLearning: (c) => (c.previous
      ? act(() => api.editMemory(user.id, c.memory_id, { expected_revision: c.revision, value: c.previous }), "Changed back")
      : act(() => api.forget(user.id, c.memory_id), "Forgotten")),
    stopSaving: () => act(() => api.stopSaving(user.id, chat.threadId), "This chat is off the record", "all").then((ok) => ok && setChat((c) => ({ ...c, saving: false, messages: [{ id: nextId++, role: "notice", text: "This chat is off the record. What was said before has been forgotten." }] }))),
    eraseAll: () => act(() => api.forgetAll(user.id), "Everything has been erased", "all").then(() => { setSelected(null); setChat(newChat()); }),
    switchUser: (name) => {
      const next = [name, ...profiles.filter((p) => userId(p) !== userId(name))].slice(0, 12);
      setProfiles(next); store.set("profiles", next); store.set("profile", name); setUser({ name, id: userId(name) }); go("chat");
    },
  };
  const openTasks = tasks.filter((t) => t.status === "open").length;
  const nav = [["chat", "Chat", ""], ["memory", "Memory", map.memories.length || ""], ["tasks", "Tasks", openTasks || ""], ["tune", "Tune-up", tune?.suggestions.length || ""]];
  const View = VIEWS[view];
  return html`<div class=${cx("shell", menu && "menu-open")}>
    <nav class="sidebar" aria-label="Main">
      <div class="brand"><img src="/assets/icon.svg" width="28" height="28" alt="" /><span>Harmony</span></div>
      <${Button} kind="primary" icon="plus" class="new-chat" onClick=${app.startChat}>New chat<//>
      <ul class="nav">${nav.map(([id, label, count]) => html`<li key=${id}><a href=${`#${id}`} aria-current=${view === id ? "page" : undefined} onClick=${() => go(id)}><${Icon} name=${id} />${label}${count !== "" && html`<span class="count">${count}</span>`}</a></li>`)}</ul>
      <div class="recent">${threads.length > 0 && html`<h2>Recent chats</h2><ul>${threads.map((t) => html`<li key=${t.thread_id}><button type="button" class=${cx(view === "chat" && chat.threadId === t.thread_id && "is-on")} onClick=${() => openThread(t.thread_id)}>${t.guest && html`<${Icon} name="lock" size=${14} />`}<span>${t.title}</span></button></li>`)}</ul>`}</div>
      <button type="button" class="account" onClick=${() => { setSettings(true); setMenu(false); }}><${Icon} name="settings" /><span>${user.name}<small>${modelName(model)}</small></span></button>
    </nav>
    <div class="scrim" onClick=${() => setMenu(false)}></div>
    <div class="topbar"><${IconButton} icon="menu" label="Menu" onClick=${() => setMenu(true)} /><strong>Harmony</strong><${IconButton} icon="plus" label="New chat" onClick=${app.startChat} /></div>
    <main class="main">${html`<${View} app=${app} />`}</main>
    ${settings && model && html`<${Settings} app=${app} onClose=${() => setSettings(false)} />`}
    <div class="toasts" role="status" aria-live="polite">${notice && html`<div class="toast" key=${notice.id}>${notice.text}</div>`}</div>
  </div>`;
}

const root = document.getElementById("app");
root.textContent = "";
render(html`<${App} />`, root);
