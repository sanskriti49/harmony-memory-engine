export class ApiError extends Error {
  constructor(message, status) { super(message); this.status = status; }
}

/** A random key that gives each guest's browser its own workspace on a shared server. Other servers ignore it. */
const freshKey = () => [...crypto.getRandomValues(new Uint8Array(24))].map((b) => b.toString(16).padStart(2, "0")).join("");
let visitor = "", shownAccount = null;
const keepVisitor = (key) => { visitor = key; try { localStorage.setItem("harmony.visitor", key); } catch { /* a new one each visit */ } };
try { visitor = localStorage.getItem("harmony.visitor") || ""; } catch { /* storage unavailable */ }
if (!visitor) keepVisitor(freshKey());

/** Every request says who this page thinks is signed in, so a page left open in another tab can't act for the wrong person. */
const headers = (body) => ({ "X-Harmony-Visitor": visitor, ...(shownAccount === null ? {} : { "X-Harmony-Account": shownAccount }), ...(body ? { "Content-Type": "application/json" } : {}) });
const showing = (account) => { shownAccount = account?.username || ""; };

let reloading = null;
/** Who is signed in has changed since this page opened. Start again, unless that was only just tried. */
const startAgain = () => { reloading ||= (async () => {
  try {
    if (Date.now() - Number(sessionStorage.getItem("harmony.reloaded")) < 10e3) return;
    sessionStorage.setItem("harmony.reloaded", Date.now());
  } catch { return; }
  await api.session().catch(() => {});
  location.reload();
})(); };

async function problem(response) {
  let detail = "";
  try { detail = (await response.json()).detail; } catch { /* not JSON */ }
  if (Array.isArray(detail)) detail = "Something in that form isn't valid. Check it and try again.";
  return new ApiError(detail || "Something went wrong. Please try again.", response.status);
}

async function request(method, path, body) {
  let response;
  try {
    response = await fetch(path, {
      method, headers: headers(body), body: body ? JSON.stringify(body) : undefined,
    });
  } catch { throw new ApiError("Can't reach Harmony. Check that it's still running.", 0); }
  if (response.status === 401 && !path.startsWith("/session")) startAgain();
  if (!response.ok) throw await problem(response);
  return response.json();
}

const u = (user) => `/users/${encodeURIComponent(user)}`;
const e = encodeURIComponent;

export const api = {
  async session() {
    const now = await request("GET", "/session");
    if (now.new_visitor) keepVisitor(freshKey());
    if (now.expired) try { sessionStorage.setItem("harmony.expired", "1"); } catch { /* they can still sign in from the menu */ }
    showing(now.account);
    return now;
  },
  async signUp(username, password, profiles) {
    const { account } = await request("POST", "/session/sign-up", { username, password, profiles });
    keepVisitor(freshKey()); // the account owns that workspace now
    showing(account);
    return account;
  },
  signIn: (username, password) => request("POST", "/session", { username, password }),
  signOut: () => request("DELETE", "/session"),
  changePassword: (current, next) => request("POST", "/session/password", { current, new: next }),
  closeAccount: (password) => request("POST", "/session/close", { password }),
  saveProfiles: (profiles) => request("PUT", "/session/profiles", { profiles }),
  setName: (user, name) => request("PUT", `${u(user)}/name`, { name }),
  model: () => request("GET", "/settings/model"),
  useKey: (body) => request("POST", "/settings/model/key", body),
  dropKey: () => request("DELETE", "/settings/model/key"),
  modelOptions: (body) => request("POST", "/settings/model/options", body),
  connectModel: (body) => request("POST", "/settings/model", body),
  map: (user) => request("GET", `${u(user)}/memory-map`),
  recall: (user, q) => request("GET", `${u(user)}/recall?q=${e(q)}`),
  addMemory: (user, body) => request("POST", `${u(user)}/memories`, body),
  editMemory: (user, id, body) => request("PATCH", `${u(user)}/memories/${e(id)}`, body),
  forget: (user, id) => request("DELETE", `${u(user)}/memories/${e(id)}`),
  /** Take back something just learned. The chats it came from stay as they are. */
  unlearn: (user, id) => request("DELETE", `${u(user)}/memories/${e(id)}?keep_chats=true`),
  forgetMemories: (user) => request("DELETE", `${u(user)}/memories?everything=false`),
  addSamples: (user) => request("POST", `${u(user)}/samples`),
  clearSamples: (user) => request("DELETE", `${u(user)}/samples`),
  forgetAll: (user) => request("DELETE", `${u(user)}/memories`),
  history: (user, id) => request("GET", `${u(user)}/memories/${e(id)}/history`),
  passport: (user) => request("GET", `${u(user)}/passport`),
  importPassport: (user, memories) => request("POST", `${u(user)}/passport`, { memories }),
  tasks: (user) => request("GET", `${u(user)}/tasks?zone=${e(Intl.DateTimeFormat().resolvedOptions().timeZone || "UTC")}`),
  addTask: (user, body) => request("POST", `${u(user)}/tasks`, { ...body, utc_offset_min: -new Date().getTimezoneOffset() }),
  reminded: (user, id, body) => request("POST", `${u(user)}/tasks/${e(id)}/reminded`, body),
  notificationKey: (user) => request("GET", `${u(user)}/devices`),
  addDevice: (user, body) => request("PUT", `${u(user)}/devices`, body),
  removeDevice: (user, endpoint) => request("DELETE", `${u(user)}/devices`, { endpoint }),
  testDevice: (user, endpoint) => request("POST", `${u(user)}/devices/test`, { endpoint }),
  editTask: (user, id, body) => request("PATCH", `${u(user)}/tasks/${e(id)}`, body),
  deleteTask: (user, id) => request("DELETE", `${u(user)}/tasks/${e(id)}`),
  tuneUp: (user) => request("POST", `${u(user)}/tune-up`),
  applyTuneUp: (user, body) => request("POST", `${u(user)}/tune-up/apply`, body),
  dismiss: (user, id) => request("POST", `${u(user)}/tune-up/${e(id)}/dismiss`),
  threads: (user, q = "", limit = 50) => request("GET", `${u(user)}/threads?limit=${limit}${q ? `&q=${e(q)}` : ""}`),
  labelThread: (user, id, changes) => request("PATCH", `/threads/${e(id)}`, { user_id: user, ...changes }),
  deleteThread: (user, id) => request("DELETE", `/threads/${e(id)}?user_id=${e(user)}`),
  prefs: (user) => request("GET", `${u(user)}/preferences`),
  setPrefs: (user, changes) => request("PATCH", `${u(user)}/preferences`, changes),
  resetPrefs: (user) => request("DELETE", `${u(user)}/preferences`),
  review: (user, id, keep) => request("POST", `${u(user)}/reviews/${e(id)}`, { keep }),
  messages: (user, id) => request("GET", `/threads/${e(id)}/messages?user_id=${e(user)}`),
  stopSaving: (user, id) => request("POST", `/threads/${e(id)}/memory-opt-out`, { user_id: user }),

  stopReply: (user, turn) => request("POST", "/chat/stop", { user_id: user, turn_id: turn }),

  /** Send a message and pass each server event to `onEvent` as it arrives. */
  async chat(body, onEvent, signal) {
    let response;
    try {
      response = await fetch("/chat/stream", {
        method: "POST", headers: headers(true), signal,
        body: JSON.stringify({ ...body, utc_offset_min: -new Date().getTimezoneOffset() }),
      });
    } catch (error) { if (signal?.aborted) throw error; throw new ApiError("Can't reach Harmony. Check that it's still running.", 0); }
    if (response.status === 401) startAgain();
    if (!response.ok) throw await problem(response);
    const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
    let buffer = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += value;
      const frames = buffer.split("\n\n");
      buffer = frames.pop();
      for (const frame of frames) if (frame.startsWith("data: ")) onEvent(JSON.parse(frame.slice(6)));
    }
  },
};

/** Asked as soon as this file arrives, while the page's other scripts are still on their way. */
export const firstSession = api.session().catch(() => ({ accounts: false, account: null, guest: false }));
