export class ApiError extends Error {
  constructor(message, status) { super(message); this.status = status; }
}

/** A random key that gives each browser its own workspace on a public demo. Other servers ignore it. */
const visitor = (() => {
  const fresh = () => [...crypto.getRandomValues(new Uint8Array(24))].map((b) => b.toString(16).padStart(2, "0")).join("");
  try {
    const key = localStorage.getItem("harmony.visitor") || fresh();
    localStorage.setItem("harmony.visitor", key);
    return key;
  } catch { return fresh(); }
})();
const headers = (body) => ({ "X-Harmony-Visitor": visitor, ...(body ? { "Content-Type": "application/json" } : {}) });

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
  if (!response.ok) throw await problem(response);
  return response.json();
}

const u = (user) => `/users/${encodeURIComponent(user)}`;
const e = encodeURIComponent;

export const api = {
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
  forgetMemories: (user) => request("DELETE", `${u(user)}/memories?everything=false`),
  bringSamples: (user) => request("POST", `${u(user)}/samples`),
  forgetAll: (user) => request("DELETE", `${u(user)}/memories`),
  history: (user, id) => request("GET", `${u(user)}/memories/${e(id)}/history`),
  passport: (user) => request("GET", `${u(user)}/passport`),
  importPassport: (user, memories) => request("POST", `${u(user)}/passport`, { memories }),
  tasks: (user) => request("GET", `${u(user)}/tasks`),
  addTask: (user, body) => request("POST", `${u(user)}/tasks`, body),
  editTask: (user, id, body) => request("PATCH", `${u(user)}/tasks/${e(id)}`, body),
  deleteTask: (user, id) => request("DELETE", `${u(user)}/tasks/${e(id)}`),
  tuneUp: (user) => request("POST", `${u(user)}/tune-up`),
  applyTuneUp: (user, body) => request("POST", `${u(user)}/tune-up/apply`, body),
  dismiss: (user, id) => request("POST", `${u(user)}/tune-up/${e(id)}/dismiss`),
  threads: (user, q = "") => request("GET", `${u(user)}/threads${q ? `?q=${e(q)}` : ""}`),
  labelThread: (user, id, changes) => request("PATCH", `/threads/${e(id)}`, { user_id: user, ...changes }),
  deleteThread: (user, id) => request("DELETE", `/threads/${e(id)}?user_id=${e(user)}`),
  prefs: (user) => request("GET", `${u(user)}/preferences`),
  setPrefs: (user, changes) => request("PATCH", `${u(user)}/preferences`, changes),
  resetPrefs: (user) => request("DELETE", `${u(user)}/preferences`),
  review: (user, id, keep) => request("POST", `${u(user)}/reviews/${e(id)}`, { keep }),
  messages: (user, id) => request("GET", `/threads/${e(id)}/messages?user_id=${e(user)}`),
  stopSaving: (user, id) => request("POST", `/threads/${e(id)}/memory-opt-out`, { user_id: user }),

  /** Send a message and pass each server event to `onEvent` as it arrives. */
  async chat(body, onEvent, signal) {
    let response;
    try {
      response = await fetch("/chat/stream", {
        method: "POST", headers: headers(true), signal,
        body: JSON.stringify({ ...body, utc_offset_min: -new Date().getTimezoneOffset() }),
      });
    } catch (error) { if (signal?.aborted) throw error; throw new ApiError("Can't reach Harmony. Check that it's still running.", 0); }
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
