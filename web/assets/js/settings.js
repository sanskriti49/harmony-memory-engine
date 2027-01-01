import { html, useEffect, useState, KINDS, Icon, cx, plural } from "./lib.js";
import { AccountSettings, NameForm } from "./account.js";
import { api } from "./api.js";
import { Button, Confirm, Dot, IconButton } from "./ui.js";
import { ModelSettings } from "./model.js";
import { PAGES } from "./sidebar.js";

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

function Reminders({ app }) {
  const n = app.notifications, { prefs, setPrefs } = app, daily = !!prefs.day_reminder;
  const why = n.needsInstall && !n.works ? "On an iPhone or iPad, first add Harmony to your Home Screen: open it in Safari, tap Share, then Add to Home Screen. Open it from there and turn this on."
    : !n.works ? "This browser can't show notifications from this address. Reminders still appear while Harmony is open."
      : n.blocked ? "Notifications from Harmony are blocked in this browser. Allow them in the site settings beside the address, then reload." : "";
  return html`<div class="form">${why ? html`<p class="hint-box">${why}</p>` : html`<div class="switches"><${Switch} label="Notify me on this device" icon="bell" on=${n.on} onChange=${(on) => (on ? n.turnOn() : n.turnOff())}
        hint="Shows a notification when something is due, even with Harmony's page closed" /></div>
      ${n.on && html`<div><${Button} kind="outline" disabled=${n.busy} onClick=${n.test}>Send a test<//></div>`}`}</div>
    <div class="form"><h3>Tasks without a time</h3><div class="switches"><${Switch} label="Remind me on the day" hint="Tasks with a time are always mentioned at that time" icon="calendar" on=${daily} onChange=${(on) => setPrefs({ day_reminder: on ? "09:00" : "" })} /></div>
      ${daily && html`<label>Time of day<input id="day-reminder" type="time" required value=${prefs.day_reminder} onBlur=${(e) => { if (e.target.value && e.target.value !== prefs.day_reminder) setPrefs({ day_reminder: e.target.value }, "Saved"); }} /></label>`}</div>
    <p class="hint-box">Harmony has to be running to send a notification. If its server was asleep, the reminder arrives when it wakes, up to a day late.</p>`;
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

function Profile({ app }) {
  const [name, setName] = useState(""), [asking, setAsking] = useState("");
  const total = app.map.memories.length;
  const saving = app.prefs.save_chats;
  const kept = app.account ? "are stored in your account on this server." : app.guest ? `are erased after a day away${app.accounts ? "" : " or when the server restarts"}.` : "are stored on the computer running Harmony.";
  return html`<div class="form"><${NameForm} key=${app.callName} app=${app} action="Save" /></div>
    <${AccountSettings} app=${app} />
    <div class="form"><h3>Profiles</h3><p class="muted">Each profile has its own memories, chats, tasks and settings. ${app.account ? "They're all part of your account." : "Profiles aren't password protected."}</p>
      <ul class="shortcut-list">${app.profiles.map((p) => html`<li key=${p}><span class="avatar" aria-hidden="true">${p.slice(0, 1).toUpperCase()}</span><span class="switch-text">${p}</span>${p === app.user.name ? html`<small>In use</small>` : html`<${Button} kind="outline" onClick=${() => app.switchUser(p)}>Switch<//>`}</li>`)}</ul>
      <form class="form-model" onSubmit=${(e) => { e.preventDefault(); if (name.trim()) app.switchUser(name.trim()); }}><label>New profile<input id="profile" maxlength="60" value=${name} placeholder="Work" onInput=${(e) => setName(e.target.value)} /></label><${Button} kind="outline" type="submit" disabled=${!name.trim()}>Create<//></form></div>
    <div class="form"><h3>Your data</h3><p class="muted">Memories, tasks and settings ${kept}${!app.canSaveChats && " Chats clear when the server restarts."}</p>
      ${app.canSaveChats ? html`<div class="switches"><${Switch} label="Save my chats" icon="chat" on=${saving} onChange=${(on) => (on ? app.saveChats(true) : setAsking("unsave"))}
          hint=${saving ? "Kept until you delete them. Private chats are left out, and so are messages Harmony can tell are about health, money, religion, children or passwords." : "Off, so chats clear when the server restarts. Turning this on also saves the ones open now."} /></div>`
        : app.accounts && html`<p class="hint-box">With an account you can save your chats too. <button type="button" class="text-btn" onClick=${() => app.openAccount("up")}>Create an account</button></p>`}
      <div class="row wrap"><${Button} kind="outline" onClick=${() => setAsking("reset")}>Reset settings<//><${Button} kind="danger-outline" onClick=${() => setAsking("erase")}>Erase everything<//></div></div>
    ${asking === "reset" && html`<${Confirm} title="Reset settings?" action="Reset settings" body="Everything you've customised for this profile, including shortcuts, goes back to how it started. Memories, chats and tasks stay."
      onConfirm=${app.resetPrefs} onClose=${() => setAsking("")} />`}
    ${asking === "unsave" && html`<${Confirm} title="Stop saving chats?" action="Erase saved chats" body="Every saved chat is erased now. Chats still open on the server can be read until it restarts."
      onConfirm=${() => app.saveChats(false)} onClose=${() => setAsking("")} />`}
    ${asking === "erase" && html`<${Confirm} title="Erase everything?" action="Erase everything" body=${`This permanently deletes ${plural(total, "memory", "memories")}, all tasks, chats and settings for ${app.displayName}. It can't be undone.`}
      onConfirm=${app.eraseAll} onClose=${() => setAsking("")} />`}`;
}

export const SECTIONS = {
  assistant: { label: "Assistant", about: "Name, tone, reply length and standing instructions", View: Assistant },
  abilities: { label: "Abilities", about: "Choose which tools it may use on your behalf", View: Abilities },
  learning: { label: "Learning", about: "Decide what gets remembered, and when", View: Learning },
  reminders: { label: "Reminders", about: "Notifications when something is due", View: Reminders },
  shortcuts: { label: "Shortcuts", about: "Save the prompts you use often", View: Shortcuts },
  appearance: { label: "Appearance", about: "Theme, accent colour, text size and spacing", View: Appearance },
  layout: { label: "Sidebar", about: "Arrange pages and choose what shows", View: Layout },
  model: { label: "Language model", about: "Paste an API key to use any model you like", View: ModelSettings },
  profile: { label: "You and your data", about: "Your name, signing in, profiles, and erasing what's saved", View: Profile },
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
