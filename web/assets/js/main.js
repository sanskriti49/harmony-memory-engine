import { html, render, useCallback, useEffect, useRef, useState, cx, dayLabel, isoDay, nameIn, store } from "./lib.js";
import { AccountDialog } from "./account.js";
import { api, firstSession } from "./api.js";
import { HomeView } from "./home.js";
import { Brand } from "./logo.js";
import { moveKind, swap } from "./motion.js";
import { forgetKey, isRemembered, keepKey, looksLikeKey, savedKey } from "./key.js";
import { ChatView, STEPS, TOOLS } from "./chat.js";
import { MemoryView } from "./memory.js";
import { TasksView } from "./tasks.js";
import { TuneView } from "./tune.js";
import { SettingsView } from "./settings.js";
import { DueNow, disconnect, useDue, useNotifications } from "./reminders.js";
import { Sidebar } from "./sidebar.js";
import { Palette } from "./palette.js";
import { IconButton } from "./ui.js";

const VIEWS = { home: HomeView, chat: ChatView, memory: MemoryView, tasks: TasksView, tune: TuneView, settings: SettingsView };
const CHATS = 50; // how many are listed at first, and how many more each time
const calm = matchMedia("(prefers-reduced-motion: reduce)");
const EMPTY_MAP = { memories: [], links: [] };
let nextId = 1;
const newChat = (guest = false) => ({ key: nextId++, threadId: null, messages: [], guest, saving: true, busy: false });
const userId = (name) => name.toLowerCase().normalize("NFKC").replace(/[^\p{L}\p{N}]+/gu, "-").replace(/^-|-$/g, "") || "me";
const readPlace = () => { const [view, section = ""] = location.hash.slice(1).split("/"); return VIEWS[view] ? { view, section } : { view: view ? "chat" : "home", section: "" }; };
const DEFAULT_PREFS = { assistant_name: "Harmony", tone: "balanced", length: "balanced", instructions: "", learning: "auto", learn_kinds: [], disabled_tools: [], day_reminder: "09:00", save_chats: false, accent: "ink",
  text_size: "medium", density: "comfortable", start_view: "chat", nav_order: ["chat", "memory", "tasks", "tune"], nav_hidden: [], show_up_next: true, show_chats: true, shortcuts: [] };
const COMMANDS = [
  { label: "Plan my day", prompt: "Plan my day" }, { label: "What do you remember about me?", prompt: "What do you remember about me?" },
  { label: "Remind me", prompt: "Remind me to {do something} {tomorrow}" }, { label: "Remember", prompt: "Remember that {something about me}" },
];

/** Profiles belong to the account when there is one, so every device shows the same list. */
const profilesOf = (session) => { const list = session.account ? session.account.profiles : store.get("profiles", ["Me"]); return list.length ? list : ["Me"]; };
const wasSignedOut = () => { try { const was = sessionStorage.getItem("harmony.expired"); sessionStorage.removeItem("harmony.expired"); return !!was; } catch { return false; } };

function App({ session: began }) {
  const [session, setSession] = useState(began), [accountDialog, setAccountDialog] = useState(() => (began.accounts && !began.account && wasSignedOut() ? "expired" : null));
  const [profiles, setProfiles] = useState(() => profilesOf(began));
  const [user, setUser] = useState(() => { const last = store.get("profile", "Me"), name = profiles.includes(last) ? last : profiles[0]; return { name, id: userId(name) }; });
  const [{ view, section }, setPlace] = useState(readPlace);
  const [prefs, setPrefsState] = useState(DEFAULT_PREFS), [theme, setThemeState] = useState(() => localStorage.getItem("harmony.theme") || "system");
  const [collapsed, setCollapsed] = useState(() => store.get("sidebar.collapsed", false)), [palette, setPalette] = useState(false);
  const [systemDark, setSystemDark] = useState(() => matchMedia("(prefers-color-scheme: dark)").matches);
  const [map, setMap] = useState(EMPTY_MAP), [tasks, setTasks] = useState([]), [threads, setThreads] = useState([]), [chatLimit, setChatLimit] = useState(CHATS);
  const [tune, setTune] = useState(null), [tuning, setTuning] = useState(false);
  const [model, setModel] = useState(null), [ready, setReady] = useState(false), [models, setModels] = useState([]), [pastedKey, setPastedKey] = useState("");
  const [chat, setChat] = useState(() => newChat());
  const [selected, setSelected] = useState(null), [draft, setDraft] = useState("");
  const [menu, setMenu] = useState(false);
  const [notice, setNotice] = useState(null);
  const current = useRef(user.id), chatRef = useRef(chat), mapRef = useRef(map), sending = useRef(null), checked = useRef(0), active = useRef(null), prefsRef = useRef(prefs), limitRef = useRef(CHATS), place = useRef({ view, section });
  current.current = user.id;
  chatRef.current = chat;
  mapRef.current = map;
  prefsRef.current = prefs;
  limitRef.current = chatLimit;

  const toast = useCallback((text) => setNotice({ text, id: nextId++ }), []);
  useEffect(() => { if (!notice) return undefined; const t = setTimeout(() => setNotice(null), 4500); return () => clearTimeout(t); }, [notice]);
  /** Follow the address bar, animating from the page being left to the one being opened. */
  const follow = useCallback(() => {
    const from = place.current, to = readPlace();
    if (from.view === to.view && from.section === to.section) { setMenu(false); return; }
    place.current = to;
    swap(() => { setPlace(to); setMenu(false); }, moveKind(from, to));
  }, []);
  useEffect(() => { addEventListener("hashchange", follow); return () => removeEventListener("hashchange", follow); }, []);
  const go = (to) => { location.hash = to; follow(); };
  useEffect(() => { const media = matchMedia("(prefers-color-scheme: dark)"), on = () => setSystemDark(media.matches); media.addEventListener("change", on); return () => media.removeEventListener("change", on); }, []);
  const dark = theme === "dark" || (theme === "system" && systemDark);
  const setTheme = (t) => {
    setThemeState(t);
    if (t === "system") { localStorage.removeItem("harmony.theme"); delete document.documentElement.dataset.theme; }
    else { localStorage.setItem("harmony.theme", t); document.documentElement.dataset.theme = t; }
  };
  const toggleSidebar = useCallback(() => setCollapsed((c) => { store.set("sidebar.collapsed", !c); return !c; }), []);
  useEffect(() => {
    const look = { accent: prefs.accent, text: prefs.text_size, density: prefs.density };
    Object.assign(document.documentElement.dataset, look);
    store.set("look", look);
    document.title = prefs.assistant_name;
  }, [prefs]);
  useEffect(() => {
    const on = (e) => {
      if (!(e.ctrlKey || e.metaKey) || e.shiftKey || e.altKey) return;
      if (e.key.toLowerCase() === "k" && !document.querySelector("dialog[open]")) { e.preventDefault(); setPalette(true); }
      if (e.key.toLowerCase() === "b") { e.preventDefault(); toggleSidebar(); }
    };
    addEventListener("keydown", on);
    return () => removeEventListener("keydown", on);
  }, []);

  // Replies for a profile the user has since left are dropped.
  const load = async (id, fetcher, apply) => { const data = await fetcher(id); if (current.current === id) apply(data); };
  const refresh = useCallback(async (what = "all") => {
    const id = current.current, jobs = [];
    if (what === "all" || what === "memory") jobs.push(load(id, api.map, setMap), load(id, api.tuneUp, setTune));
    if (what !== "tasks") jobs.push(load(id, (who) => api.threads(who, "", limitRef.current), setThreads));
    if (what === "all" || what === "tasks") jobs.push(load(id, api.tasks, setTasks));
    try { await Promise.all(jobs); } catch (e) { toast(e.message); }
  }, []);
  const refreshTune = async () => { setTuning(true); try { await load(current.current, api.tuneUp, setTune); } catch (e) { toast(e.message); } setTuning(false); };

  useEffect(() => {
    setReady(false); setMap(EMPTY_MAP); setTasks([]); setThreads([]); setTune(null); setSelected(null); setChat(newChat()); setChatLimit(CHATS);
    const id = user.id;
    Promise.all([refresh(), load(id, api.prefs, setPrefsState).catch((e) => toast(e.message))])
      .then(() => { if (current.current === id) setReady(true); });
  }, [user.id]);
  const connectKey = async (body, remember) => {
    const got = await api.useKey(body);
    if (got.needs_provider) return got;
    const { models: names, ms, ...now } = got, key = body.api_key || savedKey()?.key;
    setModel(now); setModels(names);
    checked.current = Date.now();
    if (key) keepKey({ key, provider: got.provider, model: got.model }, remember);
    return got;
  };
  /** The server forgets keys when it sleeps or restarts, so one kept in this browser is handed back when needed. */
  const checkModel = async () => {
    const mine = savedKey();
    try {
      const now = await api.model();
      checked.current = Date.now();
      setModel(now);
      if (mine && now.can_use_key && !now.own_key && (now.demo || now.provider === "local")) {
        await connectKey({ api_key: mine.key, provider: mine.provider, model: mine.model }, isRemembered());
      }
    } catch (e) { toast(mine ? `Your API key couldn't be reconnected. ${e.message}` : e.message); }
  };
  useEffect(() => { checkModel(); }, []);

  /** Run a change, refresh what it touched, and report the outcome. Resolves to the result, or null on failure. */
  const act = async (fn, done, what = "memory") => {
    try { const result = await fn(); await refresh(what); if (done) toast(done); return result ?? true; }
    catch (e) { toast(e.message); if (e.status === 404 || e.status === 409) refresh(what); return null; }
  };

  /** Show a setting straight away, save it, and put it back if saving fails. */
  const setPrefs = async (changes, done) => {
    const id = user.id, before = prefsRef.current;
    setPrefsState((p) => ({ ...p, ...changes }));
    try { const saved = await api.setPrefs(id, changes); if (current.current === id) { setPrefsState(saved); if (done) toast(done); } return saved; }
    catch (e) { if (current.current === id) { setPrefsState(before); toast(e.message); } return null; }
  };

  const patchMessage = (key, id, change) => setChat((c) => (c.key !== key ? c
    : { ...c, messages: c.messages.map((m) => (m.id === id ? { ...m, ...(typeof change === "function" ? change(m) : change) } : m)) }));

  const send = async (text, label = text, into = chatRef.current, replaces = null) => {
    const { key, threadId, guest, busy, messages: before } = into;
    if (busy || sending.current === key) return;
    if (looksLikeKey(text)) { setPastedKey(text.trim()); go("settings/model"); toast("That's an API key, so it wasn't sent as a message."); return; }
    sending.current = key;
    const mine = { id: nextId++, role: "user", text: label }, bot = nextId++;
    const begin = () => { sending.current = null; setChat((c) => ({ ...c, busy: true, messages: [...c.messages, mine, { id: bot, role: "bot", pending: true }] })); };
    // The first message turns the welcome screen into a conversation, so that change is animated.
    if (before.length) begin(); else await new Promise((done) => { swap(() => { begin(); done(); }, "talk"); });
    const patch = (change) => patchMessage(key, bot, change);
    let answered = false, sent = null, written = "", shown = 0, frame = 0;
    /** Providers send text in uneven lumps, so it's let out evenly: the further behind, the faster. */
    const flow = () => {
      frame = 0;
      if (shown >= written.length) return;
      const next = shown + Math.ceil((written.length - shown) / 12), space = written.indexOf(" ", next);
      shown = calm.matches ? written.length : space > -1 && space - next < 24 ? space : next;
      patch((m) => (m.pending ? { text: written.slice(0, shown) } : {}));
      frame = requestAnimationFrame(flow);
    };
    /** Send it again in place of the message that got no reply. */
    const retry = () => {
      setChat((c) => ({ ...c, messages: c.messages.filter((m) => m.id !== bot && m.id !== mine.id) })); setTimeout(() => sendRef.current(text, label, chatRef.current, sent));
    };
    const fail = (message) => patch({ pending: false, failed: true, text: message, retry });
    const stopper = new AbortController(), turn = crypto.getRandomValues(new Uint32Array(4)).join("-");
    active.current = { stopper, turn, patch };
    try {
      if (savedKey() && Date.now() - checked.current > 5 * 60e3) await checkModel();
      checked.current = Date.now();
      await api.chat({ user_id: user.id, thread_id: threadId, message: text, guest, turn_id: turn, ...(replaces ? { replaces } : {}) }, (e) => {
        if (e.type === "started") { sent = e.message_id; setChat((c) => (c.key === key ? { ...c, threadId: e.thread_id } : c)); }
        else if (e.type === "step" && STEPS[e.name]) patch({ status: STEPS[e.name] });
        else if (e.type === "text") { written += e.text; frame ||= requestAnimationFrame(flow); }
        else if (e.type === "restart") { written = ""; shown = 0; patch((m) => (m.pending ? { text: "" } : {})); }
        else if (e.type === "tool") patch((m) => ({ status: TOOLS[e.name] || m.status, tools: [...(m.tools || []).filter((t) => !(t.name === e.name && t.status === "running")), { name: e.name, status: e.status }] }));
        else if (e.type === "recalled") patch({ recalled: e.memories });
        else if (e.type === "error") fail(e.message);
        else if (e.type === "learned") patch({ learned: e });
        else if (e.type === "reply") {
          answered = true;
          const known = mapRef.current.memories;
          setChat((c) => {
            if (c.key !== key) return c;
            let messages = c.messages.map((m) => (m.id === bot ? { ...m, pending: false, text: e.reply || (e.status === "stopped" ? "Stopped." : ""), stopped: e.status === "stopped" && !e.reply, halted: e.status === "stopped" && !!e.reply, truncated: e.truncated, failed: e.status === "degraded", retry, clarification: e.clarification,
              recalled: [...(m.recalled || []), ...e.memory_ids.filter((x) => !m.recalled?.some((r) => r.memory_id === x))
                .map((x) => known.find((k) => k.memory_id === x)).filter(Boolean).map((k) => ({ ...k, score: 0.5, reasons: ["looked_up"] }))] } : m));
            if (e.history_retired) {
              const index = messages.findIndex((m) => m.id === mine.id);
              if (index > 0) messages = [{ id: nextId++, role: "notice", text: "Earlier messages were cleared, so nothing forgotten can come back." }, ...messages.slice(index)];
            }
            return { ...c, threadId: e.thread_id, guest: e.guest, saving: e.saving_enabled, busy: false, messages };
          });
        }
      }, stopper.signal);
      if (!answered) patch((m) => (m.failed ? {} : { pending: false, failed: true, text: "The reply was cut off. Please try again." }));
    } catch (e) {
      if (stopper.signal.aborted) patch((m) => (m.text ? { pending: false, halted: true } : { pending: false, stopped: true, text: "Stopped." }));
      else if (!answered) fail(e.message);
    }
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
      const visible = [], note = (text) => visible.push({ id: nextId++, role: "notice", text });
      t.messages.forEach((m, i) => {
        if (m.content) visible.push({ id: nextId++, role: m.role === "user" ? "user" : "bot", text: m.content });
        else if (m.left_out && !t.messages[i - 1]?.left_out) note(m.role === "user" ? "Something here wasn't saved because it looked private." : "This reply wasn't saved because it looked private.");
        if (m.unread && !t.messages[i + 1]?.unread && visible.length) note(`You've had ${prefs.assistant_name} forget something since then, so it no longer reads what's above.`);
      });
      if (t.clarification) visible.push({ id: nextId++, role: "bot", text: t.clarification.question, clarification: t.clarification });
      swap(() => setChat({ ...newChat(t.guest), threadId: id, saving: t.saving_enabled, messages: visible }), "talk");
      go("chat");
    } catch (e) { toast(e.message); }
  };

  const notifications = useNotifications(user.id, toast);
  const alarms = useDue(tasks, () => refresh("tasks"));
  /** A notification was opened. It may be for another profile than the one on screen. */
  const openReminder = (place) => {
    const [, who, ids] = place.match(/^#remind\/([^/]*)\/(.*)$/) || [];
    if (ids === undefined) { go("tasks"); return; }
    const name = profiles.find((p) => userId(p) === decodeURIComponent(who));
    if (name && name !== user.name) app.switchUser(name);
    go("tasks");
    setTimeout(() => alarms.open(ids.split(",").filter(Boolean)));
  };
  const openRef = useRef(openReminder);
  openRef.current = openReminder;
  useEffect(() => {
    if (location.hash.startsWith("#remind/")) openRef.current(location.hash);
    const heard = (e) => { if (e.data?.place) openRef.current(e.data.place); };
    navigator.serviceWorker?.addEventListener("message", heard);
    return () => navigator.serviceWorker?.removeEventListener("message", heard);
  }, []);

  const callName = nameIn(map.memories);
  /** Someone else's data must never linger on screen, so changing who is signed in starts the page afresh. */
  const freshPage = (place) => { store.drop("profile", "profiles", "name"); location.hash = place; location.reload(); };

  const app = {
    accounts: session.accounts, account: session.account, guest: session.guest, callName, rememberedName: store.get("name", ""),
    displayName: user.name !== "Me" ? user.name : callName || session.account?.username || (session.guest ? "Guest" : "Me"),
    sampled: map.memories.some((m) => m.origin === "sample"),
    openAccount: (mode) => { setMenu(false); setAccountDialog(mode); },
    signUp: async (username, password) => {
      const account = await api.signUp(username, password, profiles);
      setSession((s) => ({ ...s, account, guest: false })); setAccountDialog(null); toast("Account created. Your memories, tasks and settings are saved to it.");
    },
    signIn: async (username, password) => { await api.signIn(username, password); freshPage("chat"); },
    notifications, alarms,
    signOut: async () => { try { await disconnect(user.id); await api.signOut(); forgetKey(); freshPage("home"); } catch (e) { toast(e.message); } },
    closeAccount: async (password) => { await api.closeAccount(password); await disconnect(); forgetKey(); freshPage("home"); },
    callMe: async (name) => { const saved = await act(() => api.setName(user.id, name), callName ? "Saved" : null); if (saved) store.set("name", name); },
    addSamples: () => act(() => api.addSamples(user.id), null, "all"),
    clearSamples: () => act(() => api.clearSamples(user.id), "Sample data cleared", "all").then((ok) => { if (ok) { setSelected(null); setChat(newChat()); } }),
    user, profiles, map, tasks, threads, tune, tuning, model, ready, chat, selected, draft, view, section, prefs, theme, dark, collapsed,
    commands: [...prefs.shortcuts.map((s) => ({ ...s, mine: true })), ...COMMANDS],
    models, connectKey, pastedKey, setPastedKey,
    dropKey: async () => { try { const now = await api.dropKey(); forgetKey(); setModels([]); setModel(now); toast("Your key has been removed"); } catch (e) { toast(e.message); } },
    leaveKey: (now) => { forgetKey(); setModels([]); setModel(now); },
    flipTheme: () => swap(() => setTheme(dark ? "light" : "dark"), "theme"),
    canSaveChats: !!session.account || !session.guest,
    saveChats: async (on) => { if (await setPrefs({ save_chats: on }, on ? "Your chats are being saved" : "Saved chats erased")) refresh("threads"); },
    moreChats: threads.length >= chatLimit && (() => { limitRef.current = chatLimit + CHATS; setChatLimit(limitRef.current); refresh("threads"); }),
    setPrefs, setTheme, toggleSidebar, openThread, openPalette: () => { setMenu(false); setPalette(true); },
    /** The server ends the turn and says so. If it can't be asked, stop listening instead. */
    stop: async () => {
      const { stopper, turn, patch } = active.current;
      patch({ status: "Stopping" });
      const ended = await api.stopReply(user.id, turn).catch(() => null);
      if (!ended?.stopped) stopper.abort();
    },
    resetPrefs: async () => { try { setPrefsState(await api.resetPrefs(user.id)); toast("Settings reset"); } catch (e) { toast(e.message); } },
    /** Send a saved prompt, or open it for editing if it has {blanks} to fill in. */
    runPrompt: (prompt) => { if (/\{[^{}\n]+\}/.test(prompt)) { setDraft(prompt); go("chat"); } else { go("chat"); sendRef.current(prompt); } },
    review: (id, keep) => act(() => api.review(user.id, id, keep), null),
    finishTask: async (task) => {
      const result = await act(() => api.editTask(user.id, task.task_id, { status: "done", today: isoDay() }), null, "tasks");
      if (result) toast(result.status === "open" ? `Done. Next due ${dayLabel(result.due_on)}` : "Done");
    },
    deleteThread: async (id) => { if (await act(() => api.deleteThread(user.id, id), "Chat deleted", "threads") && chatRef.current.threadId === id) setChat(newChat()); },
    toast, go, act, refresh, refreshTune, send, setSelected, setDraft, setModel,
    setGuest: (guest) => setChat((c) => ({ ...c, guest })),
    startChat: (guest) => { swap(() => setChat(newChat(guest === true)), "talk"); go("chat"); },
    /** Ask something in a chat of its own. */
    ask: (text) => { const fresh = newChat(); swap(() => setChat(fresh), "enter"); go("chat"); sendRef.current(text, text, fresh); },
    compose: (text) => { setDraft(text); go("chat"); },
    openMemory: (id) => { if (map.memories.some((m) => m.memory_id === id)) { setSelected(id); go("memory"); } else toast("That memory has been forgotten."); },
    forget: (id) => act(() => api.forget(user.id, id), "Forgotten").then((ok) => { if (ok) setChat((c) => (c.guest ? c : newChat())); return ok; }),
    undoLearning: (c) => (c.previous
      ? act(() => api.editMemory(user.id, c.memory_id, { expected_revision: c.revision, value: c.previous }), "Changed back")
      : act(() => api.unlearn(user.id, c.memory_id), "Forgotten")),
    stopSaving: () => act(() => api.stopSaving(user.id, chat.threadId), "This chat is off the record", "all").then((ok) => ok && setChat((c) => ({ ...c, saving: false, messages: [{ id: nextId++, role: "notice", text: "This chat is off the record. What was said before has been forgotten." }] }))),
    forgetMemories: () => act(() => api.forgetMemories(user.id), "All memories deleted", "all").then((ok) => { if (ok) { setSelected(null); setChat(newChat()); } }),
    eraseAll: () => act(() => api.forgetAll(user.id), "Everything has been erased", "all").then((ok) => { if (ok) { store.drop("name"); setSelected(null); setChat(newChat()); load(user.id, api.prefs, setPrefsState).catch(() => {}); notifications.sync(); } }),
    switchUser: (name) => {
      const next = [name, ...profiles.filter((p) => userId(p) !== userId(name))].slice(0, 12);
      setProfiles(next); store.set("profile", name);
      if (session.account) api.saveProfiles(next).catch((e) => toast(e.message)); else store.set("profiles", next);
      setUser({ name, id: userId(name) }); go("chat");
    },
  };
  const View = VIEWS[view];
  const extras = html`<${DueNow} app=${app} />${palette && html`<${Palette} app=${app} onClose=${() => setPalette(false)} />`}
    ${accountDialog && html`<${AccountDialog} app=${app} start=${accountDialog} onClose=${() => setAccountDialog(null)} />`}
    <div class=${cx("toasts", view === "chat" && "is-top")} role="status" aria-live="polite">${notice && html`<div class="toast" key=${notice.id}>${notice.text}</div>`}</div>`;
  if (view === "home") return html`<${HomeView} app=${app} />${extras}`;
  return html`<div class=${cx("shell", menu && "menu-open", collapsed && "is-collapsed")}>
    <${Sidebar} app=${{ ...app, collapsed: collapsed && !menu }} />
    <div class="scrim" onClick=${() => setMenu(false)}></div>
    <div class="topbar"><${IconButton} icon="menu" label="Menu" onClick=${() => setMenu(true)} /><a class="brand" href="#home" aria-label="Home page"><${Brand} name=${prefs.assistant_name} /></a><${IconButton} icon="plus" label="New chat" onClick=${app.startChat} /></div>
    <main class="main">${html`<${View} app=${app} />`}</main>
    ${extras}
  </div>`;
}

const root = document.getElementById("app");
const session = await firstSession;
if (session.expired) disconnect(); // signed out from somewhere else, so this browser stops showing their reminders
root.textContent = "";
render(html`<${App} session=${session} />`, root);
