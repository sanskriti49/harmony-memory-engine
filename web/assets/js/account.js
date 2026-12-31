import { html, useEffect, useRef, useState, cx, plural } from "./lib.js";
import { api } from "./api.js";
import { Button, Dialog } from "./ui.js";

/** A password box that can be read back while typing, so there's no need to type it twice. */
function Password({ id, label, hint, value, onInput, isNew }) {
  const [shown, setShown] = useState(false);
  return html`<label>${label}<span class="reveal"><input id=${id} name=${id} type=${shown ? "text" : "password"} required minlength=${isNew ? 8 : undefined} maxlength="200" autocapitalize="none" spellcheck="false"
      autocomplete=${isNew ? "new-password" : "current-password"} value=${value} onInput=${(e) => onInput(e.target.value)} />
    <button type="button" class="text-btn" aria-pressed=${shown} aria-label=${`${shown ? "Hide" : "Show"} ${label.toLowerCase()}`} onClick=${() => setShown(!shown)}>${shown ? "Hide" : "Show"}</button></span>
    ${hint && html`<small>${hint}</small>`}</label>`;
}

/** Runs a form's request, keeping the button busy and showing what went wrong beside it. */
function useAttempt() {
  const [busy, setBusy] = useState(false), [problem, setProblem] = useState("");
  const attempt = (fn) => async (e) => {
    e.preventDefault();
    setBusy(true); setProblem("");
    try { await fn(); } catch (error) { setProblem(error.message); }
    setBusy(false);
  };
  return { busy, attempt, setProblem, error: problem && html`<p class="error" role="alert">${problem}</p>` };
}

export function AccountDialog({ app, start, onClose }) {
  const [mode, setMode] = useState(start === "expired" ? "in" : start), [username, setUsername] = useState(""), [password, setPassword] = useState("");
  const { busy, attempt, setProblem, error } = useAttempt();
  const joining = mode === "up", saved = app.map.memories.filter((m) => m.origin !== "sample").length, first = useRef();
  useEffect(() => { first.current?.focus(); }, [mode]);
  const about = joining ? (saved ? `The ${plural(saved, "memory", "memories")} you have so far will be kept in it.` : "Your memories, tasks and settings are kept, and follow you to any device.")
    : start === "expired" ? "You've been signed out. Sign in to get back to your memories."
    : saved ? "You'll see what's in your account. What you've added as a guest isn't moved into it." : "Your memories are where you left them.";
  return html`<${Dialog} title=${joining ? "Create your account" : "Welcome back"} onClose=${onClose}>
    <p class="muted">${about}</p>
    <form class="form" onSubmit=${attempt(() => (joining ? app.signUp : app.signIn)(username.trim(), password))}>
      <label>Username<input ref=${first} id="username" name="username" required minlength="3" maxlength="64" autocomplete="username" autocapitalize="none" spellcheck="false" value=${username} onInput=${(e) => setUsername(e.target.value)} /></label>
      <${Password} key=${mode} id="password" label="Password" isNew=${joining} value=${password} onInput=${setPassword}
        hint=${joining && "At least 8 characters. It can't be reset by email, so keep it somewhere safe."} />
      ${error}
      <${Button} kind="primary" type="submit" disabled=${busy || !username.trim() || !password}>${busy ? "One moment…" : joining ? "Create account" : "Sign in"}<//>
    </form>
    <p class="muted switch-mode">${joining ? "Already have an account?" : "New here?"} <button type="button" class="text-btn" onClick=${() => { setProblem(""); setMode(joining ? "in" : "up"); }}>${joining ? "Sign in" : "Create an account"}</button></p>
  <//>`;
}

function ChangePassword({ app, onDone }) {
  const [current, setCurrent] = useState(""), [next, setNext] = useState("");
  const { busy, attempt, error } = useAttempt();
  return html`<form class="form card" onSubmit=${attempt(async () => { await api.changePassword(current, next); app.toast("Password changed. Other devices have been signed out."); onDone(); })}>
    <input type="text" name="username" autocomplete="username" value=${app.account.username} hidden readonly />
    <${Password} id="current-password" label="Current password" value=${current} onInput=${setCurrent} />
    <${Password} id="new-password" label="New password" isNew value=${next} onInput=${setNext} hint="Your other devices will need to sign in again." />
    ${error}<footer class="row end"><${Button} onClick=${onDone}>Cancel<//><${Button} kind="primary" type="submit" disabled=${busy || !current || !next}>Change password<//></footer></form>`;
}

function CloseAccount({ app, onClose }) {
  const [password, setPassword] = useState("");
  const { busy, attempt, error } = useAttempt();
  return html`<${Dialog} title="Delete your account?" onClose=${onClose}>
    <p>Your account and everything in it, including every profile's memories, chats, tasks and settings, will be erased. It can't be undone.</p>
    <form class="form" onSubmit=${attempt(() => app.closeAccount(password))}><${Password} id="password" label="Enter your password to confirm" value=${password} onInput=${setPassword} />
      ${error}<footer class="row end"><${Button} onClick=${onClose}>Cancel<//><${Button} kind="danger" type="submit" disabled=${busy || !password}>Delete account<//></footer></form>
  <//>`;
}

/** The part of Settings about signing in. Servers without accounts don't show it. */
export function AccountSettings({ app }) {
  const [open, setOpen] = useState("");
  if (!app.accounts) return null;
  if (!app.account) return html`<div class="form"><h3>Account</h3><p class="muted">You're a guest, so what you save here is erased after a day away. An account keeps it and lets you open it on any device.</p>
    <div class="row wrap"><${Button} kind="primary" onClick=${() => app.openAccount("up")}>Create an account<//><${Button} kind="outline" onClick=${() => app.openAccount("in")}>Sign in<//></div></div>`;
  return html`<div class="form"><h3>Account</h3><p>Signed in as <strong>${app.account.username}</strong></p>
    ${open === "password" ? html`<${ChangePassword} app=${app} onDone=${() => setOpen("")} />`
      : html`<div class="row wrap"><${Button} kind="outline" onClick=${app.signOut}>Sign out<//><${Button} kind="outline" onClick=${() => setOpen("password")}>Change password<//><${Button} kind="danger-outline" onClick=${() => setOpen("close")}>Delete account<//></div>`}
    ${open === "close" && html`<${CloseAccount} app=${app} onClose=${() => setOpen("")} />`}</div>`;
}

/** Asks what to call someone. Used for a first visit, and in Settings to change it later. */
export function NameForm({ app, action, large }) {
  const [name, setName] = useState(app.callName || app.rememberedName), input = useRef();
  useEffect(() => { if (large && matchMedia("(min-width: 900px)").matches) input.current.focus(); }, []);
  const same = !!app.callName && name.trim() === app.callName;
  return html`<form class=${cx("name-form", large && "is-large")} onSubmit=${(e) => { e.preventDefault(); if (name.trim() && !same) app.callMe(name.trim()); }}>
    <label class=${cx(large && "sr")} for="your-name">What should I call you?</label>
    <input ref=${input} id="your-name" maxlength="60" autocomplete="given-name" value=${name} placeholder="Your name" onInput=${(e) => setName(e.target.value)} />
    <${Button} kind=${large ? "primary" : "outline"} type="submit" disabled=${!name.trim() || same}>${action}<//></form>`;
}
