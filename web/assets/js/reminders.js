import { html, useCallback, useEffect, useMemo, useRef, useState, store, dayLabel } from "./lib.js";
import { api } from "./api.js";
import { Button, IconButton } from "./ui.js";

const KEY = "notify"; // whether this browser was asked to show notifications, for every profile used in it
const works = isSecureContext && "serviceWorker" in navigator && "PushManager" in window && "Notification" in window;
const apple = /iP(hone|ad|od)/.test(navigator.userAgent) || (navigator.platform === "MacIntel" && navigator.maxTouchPoints > 1);
const installed = matchMedia("(display-mode: standalone)").matches || navigator.standalone === true;
export const zone = () => { try { return Intl.DateTimeFormat().resolvedOptions().timeZone || "UTC"; } catch { return "UTC"; } };

const bytes = (text) => Uint8Array.from(atob(text.replace(/-/g, "+").replace(/_/g, "/")), (c) => c.charCodeAt(0));
const sameKey = (subscription, key) => { const now = subscription.options.applicationServerKey; return !!now && String(new Uint8Array(now)) === String(key); };
const current = async () => (await navigator.serviceWorker.getRegistration("/"))?.pushManager.getSubscription();

/** Sign this browser up for a profile's reminders. Safe to repeat, which also tells the server the time zone. */
async function connect(user) {
  const key = bytes((await api.notificationKey(user)).key);
  await navigator.serviceWorker.register("/sw.js");
  const { pushManager } = await navigator.serviceWorker.ready;
  let subscription = await pushManager.getSubscription();
  if (subscription && !sameKey(subscription, key)) { await subscription.unsubscribe(); subscription = null; }
  subscription ||= await pushManager.subscribe({ userVisibleOnly: true, applicationServerKey: key });
  const { endpoint, keys } = subscription.toJSON();
  await api.addDevice(user, { endpoint, keys, zone: zone() });
  return endpoint;
}

/** Stop every notification to this browser. The address itself stops working, so this holds even if the server can't be told. */
export async function disconnect(user) {
  store.drop(KEY);
  if (!works) return;
  const subscription = await current().catch(() => null);
  if (!subscription) return;
  if (user) await api.removeDevice(user, subscription.endpoint).catch(() => {});
  await subscription.unsubscribe().catch(() => {});
}

export function useNotifications(user, toast) {
  const [on, setOn] = useState(() => works && Notification.permission === "granted" && !!store.get(KEY)), [busy, setBusy] = useState(false);
  const [asked, setAsked] = useState(() => !!store.get("notify.asked"));
  const blocked = works && Notification.permission === "denied";
  const sync = useCallback(async () => { if (works && Notification.permission === "granted" && store.get(KEY)) await connect(user).catch(() => {}); }, [user]);
  useEffect(() => { sync(); }, [sync]);
  const turnOn = async () => {
    setBusy(true);
    try {
      if (await Notification.requestPermission() === "granted") { await connect(user); store.set(KEY, true); setOn(true); toast("You'll get a notification when something is due"); }
      else toast("Your browser isn't allowing notifications from Harmony.");
    } catch (e) { toast(e.status ? e.message : "This browser couldn't turn notifications on. Its notification service may be switched off or blocked."); }
    setBusy(false);
  };
  const turnOff = async () => { setBusy(true); await disconnect(user); setOn(false); setBusy(false); };
  const test = async () => { setBusy(true); try { await api.testDevice(user, await connect(user)); } catch (e) { toast(e.message); } setBusy(false); };
  return { on, busy, blocked, works, needsInstall: apple && !installed, turnOn, turnOff, test, sync,
    offer: works && !on && !blocked && !asked, decline: () => { store.set("notify.asked", true); setAsked(true); } };
}

const LONGEST = 2 ** 31 - 1;

/** Tasks whose moment has come while this page is open. Looking again at that moment also wakes a server that sleeps. */
export function useDue(tasks, recheck) {
  const [now, setNow] = useState(Date.now), [closed, setClosed] = useState({}), [opened, setOpened] = useState([]);
  const kept = useRef(new Map()), checkRef = useRef(recheck);
  checkRef.current = recheck;
  const name = (t) => `${t.task_id} ${t.remind_at}`;
  useEffect(() => {
    const next = Math.min(...tasks.map((t) => (t.remind_at ? Date.parse(t.remind_at) : Infinity)).filter((at) => at > Date.now()));
    const look = () => { setNow(Date.now()); checkRef.current(); };
    const timer = next < Infinity ? setTimeout(look, Math.min(next - Date.now() + 500, LONGEST)) : 0;
    // A timer doesn't run while the computer sleeps.
    const back = () => { if (!document.hidden && next <= Date.now()) look(); };
    document.addEventListener("visibilitychange", back);
    return () => { clearTimeout(timer); document.removeEventListener("visibilitychange", back); };
  }, [tasks, now]);
  const due = useMemo(() => {
    const open = new Map(tasks.filter((t) => t.status === "open").map((t) => [t.task_id, t]));
    // Once the server has sent a notification it stops listing the reminder, so it's remembered here until answered.
    for (const t of open.values()) if (t.remind_at && Date.parse(t.remind_at) <= now) kept.current.set(t.task_id, name(t));
    for (const [id] of kept.current) if (!open.has(id)) kept.current.delete(id);
    return [...new Set([...opened, ...kept.current.keys()])].filter((id) => open.has(id) && !closed[kept.current.get(id) || id]).map((id) => open.get(id));
  }, [tasks, now, closed, opened]);
  const close = (id) => { setClosed((c) => ({ ...c, [kept.current.get(id) || id]: true })); setOpened((o) => o.filter((x) => x !== id)); kept.current.delete(id); };
  return { due, close, open: (ids) => { setClosed((c) => { const next = { ...c }; Object.keys(next).filter((k) => ids.includes(k.split(" ")[0])).forEach((k) => delete next[k]); return next; }); setOpened(ids); } };
}

export const whenDue = (task) => `${dayLabel(task.due_on)}${task.due_time ? ` at ${clock(task.due_time)}` : ""}`;
/** In the style of the person's own clock: 17:00 or 5:00 PM. */
export const clock = (time) => { const [h, m] = time.split(":").map(Number); return new Date(2000, 0, 1, h, m).toLocaleTimeString(undefined, { hour: "numeric", minute: "2-digit" }); };

export function DueNow({ app }) {
  const { due, close } = app.alarms;
  if (!due.length) return null;
  const answer = (task, again) => { close(task.task_id); app.act(() => api.reminded(app.user.id, task.task_id, { zone: zone(), ...(again ? { again_in_min: again } : {}) }), again ? "I'll remind you again in 10 minutes" : null, "tasks"); };
  return html`<section class="due-now" role="alert" aria-label="Reminders">${due.slice(0, 3).map((t) => html`<div class="due-card" key=${t.task_id}>
    <div class="due-what"><strong>${t.title}</strong><small>${whenDue(t)}</small></div><${IconButton} icon="close" label=${`Close reminder: ${t.title}`} onClick=${() => answer(t)} />
    <div class="row"><${Button} kind="primary" onClick=${() => { close(t.task_id); app.finishTask(t); }}>Done<//><${Button} kind="outline" onClick=${() => answer(t, 10)}>In 10 minutes<//></div>
  </div>`)}${due.length > 3 && html`<button type="button" class="due-card text-btn" onClick=${() => { due.forEach((t) => answer(t)); app.go("tasks"); }}>See ${due.length - 3} more in Tasks</button>`}</section>`;
}

/** Offered once, under the first reminder someone adds, because that's when it makes sense to ask. */
export function OfferNotifications({ app }) {
  const n = app.notifications;
  if (!n.offer) return null;
  return html`<div class="ask"><h3>Want a notification when it's due?</h3><div class="row"><${Button} kind="outline" disabled=${n.busy} onClick=${n.turnOn}>Notify me<//><${Button} onClick=${n.decline}>Not now<//></div></div>`;
}
