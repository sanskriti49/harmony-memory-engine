import { html, useEffect, useState, KINDS, Icon, cx, plural } from "./lib.js";
import { api } from "./api.js";
import { Button, Confirm, Dot, IconButton } from "./ui.js";
import { PAGES } from "./sidebar.js";

const PROVIDERS = {
  local: { name: "Built-in", hint: "Private and instant, with no account. Learns, recalls, plans and calculates, but can't write open-ended answers." },
  gemini: { name: "Google Gemini", key: true, placeholder: "gemini-3.1-flash-lite" },
  groq: { name: "Groq", key: true, placeholder: "openai/gpt-oss-20b" },
  openai: { name: "OpenAI", key: true, placeholder: "Model name" },
  ollama: { name: "Ollama", hint: "Runs on this computer. Start Ollama and download a model first.", placeholder: "qwen3:4b" },
  openai_compatible: { name: "Other server", key: true, url: true, hint: "Any server that offers an OpenAI-style API.", placeholder: "Model name" },
};
export const modelName = (m) => !m ? "" : m.provider === "local" ? "Built-in engine" : m.provider === "mock" ? "Scripted demo" : m.model || PROVIDERS[m.provider]?.name;

const Choice = ({ label, value, options, onPick }) => html`<div class="choices" role="radiogroup" aria-label=${label}>${options.map(([id, name, extra]) => html`<button type="button" key=${id} role="radio" aria-checked=${value === id} class=${cx(value === id && "is-on")} onClick=${() => onPick(id)}>${extra}${name}</button>`)}</div>`;

const Switch = ({ label, hint, on, onChange, icon, lead }) => html`<label class="switch-row">${lead || (icon && html`<${Icon} name=${icon} />`)}<span class="switch-text">${label}${hint && html`<small>${hint}</small>`}</span>
  <input type="checkbox" role="switch" checked=${on} onChange=${(e) => onChange(e.target.checked)} /><span class="switch" aria-hidden="true"></span></label>`;

const without = (list, item) => list.filter((x) => x !== item);

function Assistant({ app }) {
  const { prefs, setPrefs } = app;
  const [name, setName] = useState(prefs.assistant_name), [instructions, setInstructions] = useState(prefs.instructions);
  const changed = name.trim() !== prefs.assistant_name || instructions.trim() !== prefs.instructions;
  const save = (e) => { e.preventDefault(); setPrefs({ assistant_name: name.trim(), instructions: instructions.trim() }, "Saved"); };
  return html`<form class="form" onSubmit=${save}>
      <label>Name<input id="assistant-name" maxlength="24" required value=${name} onInput=${(e) => setName(e.target.value)} /></label>
      <label>Standing instructions<textarea id="instructions" rows="4" maxlength="1000" value=${instructions} placeholder="Use British spelling. Ask me one question at a time when I'm deciding something." onInput=${(e) => setInstructions(e.target.value)}></textarea>
        <small>Followed in every chat except private ones.</small></label>
      <footer class="row end"><${Button} kind="primary" type="submit" disabled=${!changed || !name.trim()}>Save<//></footer>
    </form>
    <div class="form"><h3>Tone</h3><${Choice} label="Tone" value=${prefs.tone} onPick=${(tone) => setPrefs({ tone })} options=${[["balanced", "Balanced"], ["warm", "Warm"], ["direct", "Direct"], ["playful", "Playful"], ["formal", "Formal"]]} />
      <h3>Reply length</h3><${Choice} label="Reply length" value=${prefs.length} onPick=${(length) => setPrefs({ length })} options=${[["short", "Short"], ["balanced", "Balanced"], ["detailed", "Detailed"]]} /></div>
    ${!app.model?.generative && html`<p class="hint-box">Tone, length and instructions take effect once you connect a language model. The built-in engine uses fixed wording. <button type="button" class="text-btn" onClick=${() => app.go("settings/model")}>Connect a model</button></p>`}`;
}

const ABILITIES = [
  ["search_memory", "Search memory", "Look things up in everything you've shared", "memory"],
  ["briefing", "Plan my day", "Gather tasks, dates and goals into a briefing", "chat"],
  ["list_tasks", "See tasks", "Read your task list", "tasks"],
  ["add_task", "Add tasks", "Create tasks and reminders when you ask", "plus"],
  ["complete_task", "Finish tasks", "Tick tasks off when you ask", "check"],
  ["calculate", "Calculator", "Work out sums exactly", "calc"],
  ["convert_units", "Unit converter", "Lengths, weights, volumes and temperatures", "repeat"],
  ["look_up_date", "Calendar", "Work out dates and how far away they are", "calendar"],
];
function Abilities({ app }) {
  const off = app.prefs.disabled_tools;
  return html`<div class="switches">${ABILITIES.map(([id, label, hint, icon]) => html`<${Switch} key=${id} label=${label} hint=${hint} icon=${icon} on=${!off.includes(id)}
    onChange=${(on) => app.setPrefs({ disabled_tools: on ? without(off, id) : [...off, id] })} />`)}</div>`;
}

const LEARNING = [
  ["auto", "Automatically", "Saves what seems worth keeping and tells you, with an Undo."],
  ["ask", "Ask me first", "Shows you what it would keep. Nothing is saved until you say so."],
  ["explicit", "Only when I say so", "Saves something only when you write “remember that…”."],
];
function Learning({ app }) {
  const { prefs, setPrefs } = app, kinds = prefs.learn_kinds;
  return html`<div class="form"><h3>When to remember</h3><div class="option-list" role="radiogroup" aria-label="When to remember">${LEARNING.map(([id, name, about]) => html`<button type="button" key=${id} role="radio" aria-checked=${prefs.learning === id} class=${cx("option", prefs.learning === id && "is-on")} onClick=${() => setPrefs({ learning: id })}><strong>${name}</strong><span>${about}</span></button>`)}</div></div>
    ${prefs.learning !== "explicit" && html`<div class="form"><h3>What to pick up from chats</h3><p class="muted">Saying “remember that…” always works, whatever is switched off here.</p>
      <div class="switches">${Object.entries(KINDS).map(([id, k]) => html`<${Switch} key=${id} label=${k.label} lead=${html`<${Dot} kind=${id} />`} on=${kinds.includes(id)} onChange=${(on) => setPrefs({ learn_kinds: on ? [...kinds, id] : without(kinds, id) })} />`)}</div></div>`}
    <p class="hint-box">Health, money, religion, children's details and passwords are never saved, whatever you choose.</p>`;
}

const ACCENTS = [["ink", "Ink"], ["blue", "Blue"], ["violet", "Violet"], ["green", "Green"], ["rose", "Rose"], ["orange", "Orange"]];
function Appearance({ app }) {
  const { prefs, setPrefs } = app;
  return html`<div class="form"><h3>Theme</h3><${Choice} label="Theme" value=${app.theme} onPick=${app.setTheme} options=${[["system", "System"], ["light", "Light"], ["dark", "Dark"]]} />
      <h3>Accent</h3><${Choice} label="Accent" value=${prefs.accent} onPick=${(accent) => setPrefs({ accent })} options=${ACCENTS.map(([id, name]) => [id, name, html`<i class="swatch" data-accent=${id}></i>`])} /></div>
    <div class="form"><h3>Text size</h3><${Choice} label="Text size" value=${prefs.text_size} onPick=${(text_size) => setPrefs({ text_size })} options=${[["small", "Small"], ["medium", "Medium"], ["large", "Large"]]} />
      <h3>Spacing</h3><${Choice} label="Spacing" value=${prefs.density} onPick=${(density) => setPrefs({ density })} options=${[["comfortable", "Comfortable"], ["compact", "Compact"]]} /></div>`;
}

function Layout({ app }) {
  const { prefs, setPrefs } = app, order = prefs.nav_order, hidden = prefs.nav_hidden;
  const move = (i, step) => { const next = [...order]; [next[i], next[i + step]] = [next[i + step], next[i]]; setPrefs({ nav_order: next }); };
  return html`<div class="form"><h3>Pages</h3><p class="muted">Hidden pages can still be opened from search.</p>
      <ul class="arrange">${order.map((id, i) => html`<li key=${id}><${Switch} label=${PAGES[id].label} icon=${id} on=${!hidden.includes(id)} onChange=${(on) => setPrefs({ nav_hidden: on ? without(hidden, id) : [...hidden, id] })} />
        <${IconButton} icon="up" label=${`Move ${PAGES[id].label} up`} disabled=${i === 0} onClick=${() => move(i, -1)} /><${IconButton} icon="down" label=${`Move ${PAGES[id].label} down`} disabled=${i === order.length - 1} onClick=${() => move(i, 1)} /></li>`)}</ul></div>
    <div class="form"><h3>Also show</h3><div class="switches"><${Switch} label="Up next" hint="Tasks due within a week, ready to tick off" icon="tasks" on=${prefs.show_up_next} onChange=${(on) => setPrefs({ show_up_next: on })} />
      <${Switch} label="Chats" hint="Pinned and recent conversations" icon="chat" on=${prefs.show_chats} onChange=${(on) => setPrefs({ show_chats: on })} /></div></div>
    <div class="form"><h3>Start on</h3><${Choice} label="Start page" value=${prefs.start_view} onPick=${(start_view) => setPrefs({ start_view })} options=${Object.entries(PAGES).map(([id, p]) => [id, p.label])} /></div>`;
}

const IDEAS = [
  { label: "Weekly review", prompt: "Look at my tasks and goals and tell me what to focus on this week" },
  { label: "Decide for me", prompt: "Help me choose between {option one} and {option two}, using what you know about me" },
  { label: "Draft a message", prompt: "Write a short, friendly message to {person} about {topic}" },
];
function Shortcuts({ app }) {
  const list = app.prefs.shortcuts;
  const [editing, setEditing] = useState(null), [label, setLabel] = useState(""), [prompt, setPrompt] = useState("");
  const open = (i) => { setEditing(i); setLabel(list[i]?.label || ""); setPrompt(list[i]?.prompt || ""); };
  const save = async (e) => {
    e.preventDefault();
    const item = { label: label.trim(), prompt: prompt.trim() };
    if (await app.setPrefs({ shortcuts: editing === list.length ? [...list, item] : list.map((s, i) => (i === editing ? item : s)) }, "Saved")) setEditing(null);
  };
  const form = html`<form class="form card" onSubmit=${save}><label>Name<input id="shortcut-label" required maxlength="40" value=${label} placeholder="Weekly review" onInput=${(e) => setLabel(e.target.value)} /></label>
    <label>What to send<textarea id="shortcut-prompt" required rows="3" maxlength="1000" value=${prompt} onInput=${(e) => setPrompt(e.target.value)}></textarea><small>Put anything you want to fill in each time in braces, like {person}.</small></label>
    <footer class="row end"><${Button} onClick=${() => setEditing(null)}>Cancel<//><${Button} kind="primary" type="submit" disabled=${!label.trim() || !prompt.trim()}>Save<//></footer></form>`;
  const unused = IDEAS.filter((idea) => !list.some((s) => s.label === idea.label));
  return html`<p class="muted">Type / in a chat to use one, or pick it from the start screen or search.</p>
    <ul class="shortcut-list">${list.map((s, i) => html`<li key=${s.label + i}>${editing === i ? form : html`<${Icon} name="bolt" size=${18} /><span class="switch-text">${s.label}<small>${s.prompt}</small></span>
      <${IconButton} icon="edit" label=${`Edit ${s.label}`} onClick=${() => open(i)} /><${IconButton} icon="trash" label=${`Delete ${s.label}`} onClick=${() => { setEditing(null); app.setPrefs({ shortcuts: list.filter((_, j) => j !== i) }); }} />`}</li>`)}</ul>
    ${editing === list.length ? form : list.length < 24 && html`<div><${Button} kind="outline" icon="plus" onClick=${() => open(list.length)}>New shortcut<//></div>`}
    ${unused.length > 0 && list.length < 24 && html`<div class="form"><h3>Ideas to start with</h3><ul class="shortcut-list">${unused.map((idea) => html`<li key=${idea.label}><span class="switch-text">${idea.label}<small>${idea.prompt}</small></span><${Button} kind="outline" onClick=${() => app.setPrefs({ shortcuts: [...list, idea] }, "Added")}>Add<//></li>`)}</ul></div>`}`;
}

function Model({ app }) {
  const current = app.model;
  const [provider, setProvider] = useState(PROVIDERS[current.provider] ? current.provider : "local");
  const [key, setKey] = useState(""), [url, setUrl] = useState(current.base_url || "");
  const [model, setModel] = useState(current.provider === provider ? current.model : "");
  const [options, setOptions] = useState([]), [busy, setBusy] = useState(""), [error, setError] = useState("");
  if (!current.can_change) return html`<p class="muted">${current.demo ? "The model can't be changed in the demo. Run Harmony yourself to connect Gemini, Groq, OpenAI, Ollama or another provider." : "The language model is set by whoever runs this server."}</p>`;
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

function Profile({ app }) {
  const [name, setName] = useState(""), [asking, setAsking] = useState("");
  const total = app.map.memories.length;
  return html`<div class="form"><p class="muted">Each profile has its own memories, chats, tasks and settings. Profiles aren't password protected.</p>
      <ul class="shortcut-list">${app.profiles.map((p) => html`<li key=${p}><span class="avatar" aria-hidden="true">${p.slice(0, 1).toUpperCase()}</span><span class="switch-text">${p}</span>${p === app.user.name ? html`<small>In use</small>` : html`<${Button} kind="outline" onClick=${() => app.switchUser(p)}>Switch<//>`}</li>`)}</ul>
      <form class="form-model" onSubmit=${(e) => { e.preventDefault(); if (name.trim()) app.switchUser(name.trim()); }}><label>New profile<input id="profile" maxlength="60" value=${name} placeholder="Work" onInput=${(e) => setName(e.target.value)} /></label><${Button} kind="outline" type="submit" disabled=${!name.trim()}>Create<//></form></div>
    <div class="form"><h3>Your data</h3><p class="muted">Memories, tasks and settings ${app.model.demo ? "are kept only while this demo is open to you, and erased after a day without a visit." : "are stored on the computer running Harmony. Chat text is never written to disk and clears when it restarts."}</p>
      <div class="row wrap"><${Button} kind="outline" onClick=${() => setAsking("reset")}>Reset settings<//><${Button} kind="danger-outline" onClick=${() => setAsking("erase")}>Erase everything<//></div></div>
    ${asking === "reset" && html`<${Confirm} title="Reset settings?" action="Reset settings" body="Everything you've customised for this profile, including shortcuts, goes back to how it started. Memories, chats and tasks stay."
      onConfirm=${app.resetPrefs} onClose=${() => setAsking("")} />`}
    ${asking === "erase" && html`<${Confirm} title="Erase everything?" action="Erase everything" body=${`This permanently deletes ${plural(total, "memory", "memories")}, all tasks, chats and settings for ${app.user.name}. It can't be undone.`}
      onConfirm=${app.eraseAll} onClose=${() => setAsking("")} />`}`;
}

export const SECTIONS = {
  assistant: { label: "Assistant", about: "Name, tone, reply length and standing instructions", View: Assistant },
  abilities: { label: "Abilities", about: "Choose which tools it may use on your behalf", View: Abilities },
  learning: { label: "Learning", about: "Decide what gets remembered, and when", View: Learning },
  shortcuts: { label: "Shortcuts", about: "Save the prompts you use often", View: Shortcuts },
  appearance: { label: "Appearance", about: "Theme, accent colour, text size and spacing", View: Appearance },
  layout: { label: "Sidebar", about: "Arrange pages and choose what shows", View: Layout },
  model: { label: "Language model", about: "Connect the model that writes replies", View: Model },
  profile: { label: "Profiles and data", about: "Switch profile, reset or erase", View: Profile },
};

export function SettingsView({ app }) {
  const id = SECTIONS[app.section] ? app.section : "assistant", section = SECTIONS[id];
  useEffect(() => { document.querySelector(".settings-list [aria-current]")?.scrollIntoView({ block: "nearest", inline: "center" }); }, [id]);
  if (!app.ready || !app.model) return null;
  return html`<div class="page"><div class="settings">
    <nav class="settings-list" aria-label="Settings"><h1>Settings</h1><ul>${Object.entries(SECTIONS).map(([key, s]) => html`<li key=${key}><a href=${`#settings/${key}`} aria-current=${key === id ? "page" : undefined}>${s.label}</a></li>`)}</ul></nav>
    <section class="settings-body" aria-label=${section.label} key=${id + app.user.id}><header><h2>${section.label}</h2><p class="muted">${section.about}.</p></header><${section.View} app=${app} /></section>
  </div></div>`;
}
