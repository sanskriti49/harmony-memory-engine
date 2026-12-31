import { html, useState, cx, plural } from "./lib.js";
import { api } from "./api.js";
import { Button, Confirm, Dialog } from "./ui.js";

const PROVIDERS = {
  local: { name: "Built-in", hint: "Private and instant, with no account. Learns, recalls, plans and calculates, but can't write open-ended answers." },
  gemini: { name: "Google Gemini", key: true, placeholder: "gemini-3.1-flash-lite" },
  groq: { name: "Groq", key: true, placeholder: "openai/gpt-oss-20b" },
  openai: { name: "OpenAI", key: true, placeholder: "Model name" },
  ollama: { name: "Ollama", hint: "Runs on this computer. Start Ollama and download a model first.", placeholder: "qwen3:4b" },
  openai_compatible: { name: "Other server", key: true, url: true, hint: "Any server that offers an OpenAI-style API.", placeholder: "Model name" },
};
export const modelName = (m) => !m ? "" : m.provider === "local" ? "Built-in engine" : m.provider === "mock" ? "Scripted demo" : m.model || PROVIDERS[m.provider]?.name;

function ModelSettings({ app }) {
  const current = app.model;
  const [provider, setProvider] = useState(PROVIDERS[current.provider] ? current.provider : "local");
  const [key, setKey] = useState(""), [url, setUrl] = useState(current.base_url || "");
  const [model, setModel] = useState(current.provider === provider ? current.model : "");
  const [options, setOptions] = useState([]), [busy, setBusy] = useState(""), [error, setError] = useState("");
  const p = PROVIDERS[provider];
  const body = () => ({ provider, model: model.trim(), api_key: key.trim(), base_url: p.url ? url.trim() : "" });
  const pick = (id) => { setProvider(id); setOptions([]); setError(""); setKey(""); setModel(current.provider === id ? current.model : ""); };
  const attempt = async (name, fn) => { setBusy(name); setError(""); try { await fn(); } catch (e) { setError(e.message); } setBusy(""); };
  const list = () => attempt("list", async () => {
    const { models } = await api.modelOptions(body());
    setOptions(models);
    if (!models.length) setError("That provider has no models available.");
    else if (!models.includes(model)) setModel(models.find((m) => m === p.placeholder) || "");
  });
  const connect = (e) => { e.preventDefault(); attempt("connect", async () => { app.setModel(await api.connectModel(body())); setKey(""); app.toast(provider === "local" ? "Using the built-in engine" : "Connected"); }); };
  const active = current.provider === provider;
  return html`<form class="form" onSubmit=${connect}>
    <h3>Language model</h3>
    <div class="choices" role="radiogroup" aria-label="Language model provider">${Object.entries(PROVIDERS).map(([id, x]) => html`<button type="button" key=${id} role="radio" aria-checked=${provider === id} class=${cx(provider === id && "is-on")} onClick=${() => pick(id)}>${x.name}${current.provider === id ? html`<small>In use</small>` : null}</button>`)}</div>
    ${p.hint && html`<p class="muted">${p.hint}</p>`}
    ${p.url && html`<label>Server address<input id="model-url" type="url" required value=${url} placeholder="https://example.com/v1" onInput=${(e) => setUrl(e.target.value)} /></label>`}
    ${p.key && html`<label>API key<input id="model-key" type="password" autocomplete="off" value=${key} placeholder=${active ? "Saved for this session" : ""} onInput=${(e) => setKey(e.target.value)} /><small>Kept in memory until Harmony restarts, never written to disk. To keep it, set it in the .env file. Your messages and relevant memories are sent to this provider.</small></label>`}
    ${provider !== "local" && html`<div class="form-model"><label>Model${options.length ? html`<select id="model-name" required value=${model} onChange=${(e) => setModel(e.target.value)}><option value="" disabled>Choose a model</option>${options.map((o) => html`<option value=${o}>${o}</option>`)}</select>`
        : html`<input id="model-name" required value=${model} placeholder=${p.placeholder} onInput=${(e) => setModel(e.target.value)} />`}</label>
      <${Button} kind="outline" disabled=${!!busy} onClick=${list}>${busy === "list" ? "Loading…" : "See models"}<//></div>`}
    ${error && html`<p class="error" role="alert">${error}</p>`}
    ${!(provider === "local" && active) && html`<footer class="row end"><${Button} kind="primary" type="submit" disabled=${!!busy}>${busy === "connect" ? "Testing…" : provider === "local" ? "Use built-in" : "Connect"}<//></footer>`}
    ${!current.semantic_search && html`<p class="error">Search by meaning is unavailable because its model couldn't be downloaded. Harmony is matching words instead. Restart with an internet connection to fix this.</p>`}
  </form>`;
}

export function Settings({ app, onClose }) {
  const [name, setName] = useState(app.user.name);
  const [erase, setErase] = useState(false);
  const [theme, setTheme] = useState(() => localStorage.getItem("harmony.theme") || "system");
  const chooseTheme = (t) => {
    setTheme(t);
    if (t === "system") { localStorage.removeItem("harmony.theme"); delete document.documentElement.dataset.theme; }
    else { localStorage.setItem("harmony.theme", t); document.documentElement.dataset.theme = t; }
  };
  const total = app.map.memories.length;
  return html`<${Dialog} title="Settings" onClose=${onClose} wide>
    ${app.model?.can_change ? html`<${ModelSettings} app=${app} />` : html`<p class="muted">The language model is set by whoever runs this server.</p>`}
    <form class="form" onSubmit=${(e) => { e.preventDefault(); if (name.trim()) { app.switchUser(name.trim()); onClose(); } }}>
      <h3>Profile</h3><p class="muted">Each profile has its own memories, chats and tasks. Type a new name to start a separate one. Profiles aren't password protected.</p>
      <div class="form-model"><label>Name<input id="profile" list="profiles" maxlength="60" value=${name} onInput=${(e) => setName(e.target.value)} /></label>
        <datalist id="profiles">${app.profiles.map((p) => html`<option value=${p} />`)}</datalist>
        <${Button} kind="outline" type="submit" disabled=${!name.trim() || name.trim() === app.user.name}>Switch<//></div>
    </form>
    <div class="form"><h3>Appearance</h3><div class="choices" role="radiogroup" aria-label="Theme">${["system", "light", "dark"].map((t) => html`<button type="button" key=${t} role="radio" aria-checked=${theme === t} class=${cx(theme === t && "is-on")} onClick=${() => chooseTheme(t)}>${t[0].toUpperCase() + t.slice(1)}</button>`)}</div></div>
    <div class="form"><h3>Your data</h3><p class="muted">Memories and tasks are stored on the computer running Harmony. Chat text is never written to disk and clears when it restarts.</p>
      <div class="row"><${Button} kind="danger-outline" onClick=${() => setErase(true)}>Erase everything<//></div></div>
    ${erase && html`<${Confirm} title="Erase everything?" action="Erase everything" body=${`This permanently deletes ${plural(total, "memory", "memories")}, all tasks and all chats for ${app.user.name}. It can't be undone.`}
      onConfirm=${async () => { await app.eraseAll(); onClose(); }} onClose=${() => setErase(false)} />`}
  <//>`;
}
