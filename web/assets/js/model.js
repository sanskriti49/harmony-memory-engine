import { html, useEffect, useMemo, useState, Icon, cx, plural } from "./lib.js";
import { api } from "./api.js";
import { isRemembered, savedKey } from "./key.js";
import { Button } from "./ui.js";

const LOCAL = {
  local: { name: "Built-in", hint: "Private and instant, with no account. Learns, recalls, plans and calculates, but can't write open-ended answers." },
  ollama: { name: "Ollama", hint: "Runs on this computer. Start Ollama and download a model first.", placeholder: "qwen3:4b" },
  openai_compatible: { name: "Other server", key: true, url: true, hint: "Any server that offers an OpenAI-style API.", placeholder: "Model name" },
};
const providerName = (m) => m.providers?.find((p) => p.id === m.provider)?.name || LOCAL[m.provider]?.name || m.provider;
export const modelName = (m) => !m ? "" : m.provider === "local" ? "Built-in engine" : m.provider === "mock" ? "Scripted demo" : m.model || providerName(m);
const seconds = (ms) => `${(ms / 1000).toFixed(1)} s`;
const SHOWN = 40;

function KeyBox({ app, connect, busy, problem, asking }) {
  const [key, setKey] = useState(""), [remember, setRemember] = useState(isRemembered);
  const { providers } = app.model, free = providers.filter((p) => p.free);
  const go = (value, provider) => connect({ api_key: value.trim(), ...(provider ? { provider } : {}) }, remember).then((ok) => { if (ok) setKey(""); });
  useEffect(() => { if (app.pastedKey) { const value = app.pastedKey; app.setPastedKey(""); setKey(value); go(value); } }, [app.pastedKey]);
  const paste = (e) => {
    const text = e.clipboardData.getData("text").trim();
    if (text.length < 20 || /\s/.test(text)) return;
    e.preventDefault();
    setKey(text);
    go(text);
  };
  return html`<form class="form" onSubmit=${(e) => { e.preventDefault(); if (key.trim()) go(key); }}>
    <div class="form-model"><label>API key<input id="model-key" type="password" autocomplete="off" spellcheck="false" value=${key} disabled=${!!busy} placeholder="Paste a key and Harmony does the rest" onPaste=${paste} onInput=${(e) => setKey(e.target.value)} /></label>
      <${Button} kind="primary" type="submit" disabled=${!!busy || !key.trim()}>${busy === "key" ? "Connecting…" : "Connect"}<//></div>
    ${busy === "key" && html`<p class="working" role="status"><span class="pulse"></span>Checking the key and finding a model that answers…</p>`}
    ${asking && html`<div class="ask"><h3>Whose key is this?</h3><p class="muted">Its format doesn't say, so Harmony hasn't sent it to anyone.</p>
      <div class="choices">${[...providers].sort((a, b) => ["deepseek", "mistral"].includes(b.id) - ["deepseek", "mistral"].includes(a.id)).map((p) => html`<button type="button" key=${p.id} disabled=${!!busy} onClick=${() => go(key, p.id)}>${p.name}</button>`)}</div></div>`}
    ${problem && html`<p class="error" role="alert">${problem}</p>`}
    <label class="switch-row"><span class="switch-text">Remember on this device<small>Leave this off on a shared computer. The key is then forgotten when you close this tab.</small></span>
      <input type="checkbox" role="switch" checked=${remember} onChange=${(e) => setRemember(e.target.checked)} /><span class="switch" aria-hidden="true"></span></label>
    <p class="muted">${app.model.demo ? "Your key is used only for your own chats. It passes through this demo's server, which holds it in memory and never saves it." : "The key is held in memory and never written to Harmony's files."} Your messages and relevant memories go to the provider you connect, and it may charge you.</p>
    <p class="key-links"><span>No key yet? Free ones:</span>${free.map((p) => html`<a key=${p.id} href=${p.key_page} target="_blank" rel="noreferrer">${p.name}</a>`)}</p>
  </form>`;
}

/** Every chat model the key can use. Picking one tests it with a short message, then switches to it. */
function Models({ app, connect, busy, results }) {
  const [query, setQuery] = useState("");
  const { model } = app.model, names = app.models;
  const found = useMemo(() => {
    const words = query.toLowerCase().split(/\s+/).filter(Boolean), rank = (n) => (n === model ? 0 : results[n] ? 1 : 2);
    return names.filter((n) => words.every((w) => n.toLowerCase().includes(w))).sort((a, b) => rank(a) - rank(b));
  }, [names, query, model, results]);
  if (!names.length) return html`<div><${Button} kind="outline" disabled=${!!busy} onClick=${() => connect({ model }, isRemembered())}>${busy ? "Loading…" : "Show other models"}<//></div>`;
  return html`<div class="form"><h3>Try another model</h3>
    <label class="search"><${Icon} name="search" /><span class="sr">Find a model</span><input id="find-model" type="search" value=${query} placeholder=${`Search ${plural(names.length, "model")}`} onInput=${(e) => setQuery(e.target.value)} /></label>
    <ul class="model-list">${found.slice(0, SHOWN).map((name) => {
      const result = results[name], current = name === model;
      return html`<li key=${name}><button type="button" disabled=${!!busy} aria-current=${current ? "true" : undefined} onClick=${() => !current && connect({ model: name }, isRemembered())}>
        <span class="switch-text">${name}${result?.error && html`<small class="is-late">${result.error}</small>`}</span>
        <small>${busy === name ? "Testing…" : current ? "In use" : ""}${result?.ms ? `${current || busy === name ? ", " : ""}${seconds(result.ms)}` : ""}</small></button></li>`;
    })}</ul>
    ${found.length > SHOWN && html`<p class="muted">Showing ${SHOWN} of ${found.length}. Search to narrow them down.</p>`}
    ${!found.length && html`<p class="muted">No model matches that.</p>`}
  </div>`;
}

/** For someone running Harmony themselves: models that need no key, or live at an address of their own. */
function Elsewhere({ app }) {
  const current = app.model;
  const [provider, setProvider] = useState(LOCAL[current.provider] ? current.provider : "local"), [key, setKey] = useState(""), [url, setUrl] = useState(current.base_url || "");
  const [model, setModel] = useState(current.provider === provider ? current.model : ""), [options, setOptions] = useState([]), [busy, setBusy] = useState(""), [error, setError] = useState("");
  const p = LOCAL[provider], active = current.provider === provider;
  const body = () => ({ provider, model: model.trim(), api_key: key.trim(), base_url: p.url ? url.trim() : "" });
  const pick = (id) => { setProvider(id); setOptions([]); setError(""); setKey(""); setModel(current.provider === id ? current.model : ""); };
  const attempt = async (name, fn) => { setBusy(name); setError(""); try { await fn(); } catch (e) { setError(e.message); } setBusy(""); };
  const list = () => attempt("list", async () => {
    const { models } = await api.modelOptions(body());
    setOptions(models);
    if (!models.length) setError("That provider has no models available.");
    else if (!models.includes(model)) setModel(models.find((m) => m === p.placeholder) || "");
  });
  const connect = (e) => { e.preventDefault(); attempt("connect", async () => { const next = await api.connectModel(body()); app.leaveKey(next); setKey(""); app.toast(provider === "local" ? "Using the built-in engine" : "Connected"); }); };
  return html`<form class="form" onSubmit=${connect}><h3>Without a provider's key</h3>
    <div class="choices" role="radiogroup" aria-label="Other ways to run a model">${Object.entries(LOCAL).map(([id, x]) => html`<button type="button" key=${id} role="radio" aria-checked=${provider === id} class=${cx(provider === id && "is-on")} onClick=${() => pick(id)}>${x.name}${current.provider === id ? html`<small>In use</small>` : null}</button>`)}</div>
    <p class="muted">${p.hint}</p>
    ${p.url && html`<label>Server address<input id="model-url" type="url" required value=${url} placeholder="https://example.com/v1" onInput=${(e) => setUrl(e.target.value)} /></label>`}
    ${p.key && html`<label>API key, if it needs one<input id="server-key" type="password" autocomplete="off" value=${key} placeholder=${active ? "Saved for this session" : ""} onInput=${(e) => setKey(e.target.value)} /></label>`}
    ${provider !== "local" && html`<div class="form-model"><label>Model${options.length ? html`<select id="model-name" required value=${model} onChange=${(e) => setModel(e.target.value)}><option value="" disabled>Choose a model</option>${options.map((o) => html`<option value=${o}>${o}</option>`)}</select>`
        : html`<input id="model-name" required value=${model} placeholder=${p.placeholder} onInput=${(e) => setModel(e.target.value)} />`}</label>
      <${Button} kind="outline" disabled=${!!busy} onClick=${list}>${busy === "list" ? "Loading…" : "See models"}<//></div>`}
    ${error && html`<p class="error" role="alert">${error}</p>`}
    ${!(provider === "local" && active) && html`<footer class="row end"><${Button} kind="outline" type="submit" disabled=${!!busy}>${busy === "connect" ? "Testing…" : provider === "local" ? "Use built-in" : "Connect"}<//></footer>`}
  </form>`;
}

export function ModelSettings({ app }) {
  const current = app.model;
  const [busy, setBusy] = useState(""), [problem, setProblem] = useState(""), [asking, setAsking] = useState(false), [results, setResults] = useState({});
  if (!current.can_use_key) return html`<p class="muted">The language model is set by whoever runs this server.</p>`;
  const hosted = current.providers.some((p) => p.id === current.provider);
  const mine = current.own_key || (!current.demo && hosted);
  /** Resolves to true once a model has answered. */
  const connect = async (body, remember) => {
    const switching = !body.api_key;
    setBusy(switching ? body.model : "key"); setProblem(""); setAsking(false);
    let ok = false;
    try {
      const got = await app.connectKey(switching ? { ...body, api_key: savedKey()?.key || "", ...(savedKey() ? { provider: savedKey().provider } : {}) } : body, remember);
      if (got.needs_provider) setAsking(true);
      else { ok = true; setResults((r) => ({ ...(switching ? r : {}), [got.model]: { ms: got.ms } })); app.toast(`Now using ${got.model}`); }
    } catch (e) { if (switching) setResults((r) => ({ ...r, [body.model]: { error: e.message } })); else setProblem(e.message); }
    setBusy("");
    return ok;
  };
  const time = results[current.model]?.ms;
  return html`<div class="form model-now"><div class="switch-row"><${Icon} name="chip" /><span class="switch-text">${modelName(current)}<small>${mine ? `${providerName(current)}, with your key${time ? `. Answered a test in ${seconds(time)}` : ""}` : current.demo ? "Shared by everyone trying this demo" : current.provider === "local" ? "Runs inside Harmony" : providerName(current)}</small></span>
      ${mine && html`<${Button} kind="outline" disabled=${!!busy} onClick=${app.dropKey}>Stop using my key<//>`}</div>
    ${mine && html`<${Models} app=${app} connect=${connect} busy=${busy} results=${results} />`}</div>
    <div class="form"><h3>${mine ? "Use a different key" : "Use your own key"}</h3><${KeyBox} app=${app} connect=${connect} busy=${busy} problem=${problem} asking=${asking} /></div>
    ${current.can_change && html`<${Elsewhere} app=${app} />`}
    ${!current.semantic_search && html`<p class="error">Search by meaning is unavailable because its model couldn't be downloaded. Harmony is matching words instead. Restart with an internet connection to fix this.</p>`}`;
}
