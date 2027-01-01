import { html, useEffect, useLayoutEffect, useRef, useState, Icon, KINDS, cx, plural, readable, kindOf } from "./lib.js";
import { api } from "./api.js";
import { NameForm } from "./account.js";
import { Markdown } from "./markdown.js";
import { modelName } from "./model.js";
import { OfferNotifications } from "./reminders.js";
import { Ring } from "./ring.js";
import { Waiting } from "./tune.js";
import { Button, Confirm, Dot, IconButton } from "./ui.js";

const STEPS = {
  retrieve_memories: "Recalling what's relevant", generate_response: "Thinking", extract_candidates: "Reading what you'd like kept",
  reconcile: "Checking it against what I know", commit_mutations: "Saving", resolve_reference: "Finding what you mean",
  forget_commit: "Forgetting", inspect_memories: "Looking through your memories",
};
const TOOLS = {
  search_memory: "Searching your memories", briefing: "Gathering your plans", list_tasks: "Checking your tasks", add_task: "Adding a task",
  complete_task: "Ticking off a task", calculate: "Calculating", convert_units: "Converting units", look_up_date: "Checking the calendar",
};
const TOOL_DONE = {
  search_memory: "searched your memories", briefing: "gathered your plans", list_tasks: "checked your tasks", add_task: "added a task",
  complete_task: "ticked off a task", calculate: "calculated exactly", convert_units: "converted units", look_up_date: "checked the calendar",
};
const REASONS = {
  standing_communication_preference: "Shapes every reply", measurement_dimension: "Your preferred units",
  applicability_match: "Fits this topic", applicability_corroborated: "Fits this topic", content_match: "Matches your message", looked_up: "Looked up for this reply",
};
const WITHHELD = { health: "health", financial: "money", religion: "religion", children: "children", credentials: "password" };

function Learned({ learned, app }) {
  const [undone, setUndone] = useState({});
  const undo = async (change) => {
    if (await app.undoLearning(change)) setUndone((u) => ({ ...u, [change.memory_id]: true }));
  };
  if (!learned) return null;
  return html`<ul class="learned">
    ${learned.changes.map((c) => c.op === "removed"
      ? html`<li key=${c.memory_id}><span class="learned-mark"><${Icon} name="check" size=${14} /></span><span>Removed something that's no longer true</span></li>`
      : html`<li key=${c.memory_id} class=${undone[c.memory_id] && "is-undone"}>
          <${Dot} kind=${c.kind} />
          <span>${c.op === "added" ? "Remembered" : "Updated"}: <strong>${readable(c.value)}</strong>
            ${c.previous && html`<span class="muted"> (was “${readable(c.previous)}”)</span>`}</span>
          ${undone[c.memory_id] ? html`<span class="muted">Undone</span>`
            : html`<button type="button" class="text-btn" onClick=${() => undo(c)}>Undo</button>`}
        </li>`)}
    ${learned.withheld.map((w) => html`<li key=${w}><span class="learned-mark"><${Icon} name="lock" size=${14} /></span>
      <span>Not saved: ${WITHHELD[w] || "sensitive"} details stay out of memory</span></li>`)}
    ${learned.error && learned.error !== "still_working" && html`<li><span class="learned-mark"><${Icon} name="close" size=${14} /></span><span>Couldn't check this message for things to remember</span></li>`}
  </ul>`;
}

function Clarify({ options, onPick, disabled }) {
  return html`<div class="clarify">
    ${options.filter((o) => o.memory_id).map((o) => html`<${Button} kind="outline" key=${o.option} disabled=${disabled} onClick=${() => onPick(String(o.option), readable(o.label))}>${readable(o.label)}<//>`)}
    ${options.length > 1 && html`<${Button} disabled=${disabled} onClick=${() => onPick("all", "All of them")}>All of them<//>`}
    <${Button} disabled=${disabled} onClick=${() => onPick("none", options.length > 1 ? "None of them" : "Keep it")}>${options.length > 1 ? "None" : "Keep it"}<//>
  </div>`;
}

function Message({ m, app, last, onPick }) {
  const [copied, setCopied] = useState(false);
  if (m.role === "notice") return html`<p class="notice">${m.text}</p>`;
  if (m.role === "user") return html`<div class="msg msg-user"><p>${m.text}</p></div>`;
  const used = (m.recalled || []).filter((r) => !r.reasons?.includes("standing_communication_preference"));
  const tools = [...new Set((m.tools || []).filter((t) => t.status === "done").map((t) => TOOL_DONE[t.name]).filter(Boolean))];
  const asking = m.clarification && last;
  const copy = async () => {
    try { await navigator.clipboard.writeText(m.text); setCopied(true); setTimeout(() => setCopied(false), 1500); } catch { app.toast("Couldn't copy. Select the text instead."); }
  };
  return html`<div class=${cx("msg msg-bot", m.failed && "is-failed", m.pending && m.text && "is-writing")} aria-busy=${m.pending ? "true" : undefined}>
    ${m.pending && !m.text ? html`<p class="working" role="status"><span class="pulse"></span>${m.status || "Thinking"}…</p>` : html`<${Markdown} text=${asking ? m.text.split(" (1) ")[0] : m.text} writing=${!!m.pending} />`}
    ${asking && html`<${Clarify} options=${m.clarification.options} onPick=${onPick} />`}
    ${m.failed && html`<${Button} kind="outline" onClick=${m.retry}>Try again<//>`}
    ${m.truncated && last && html`<${Button} kind="outline" onClick=${() => app.send("Continue")}>Continue<//>`}
    ${last && !m.pending && m.tools?.some((t) => t.name === "add_task" && t.status === "done") && html`<${OfferNotifications} app=${app} />`}
    <${Learned} learned=${m.learned} app=${app} />
    ${m.learned?.waiting?.length > 0 && html`<div class="ask"><h3>Shall I remember ${m.learned.waiting.length === 1 ? "this" : "these"}?</h3><${Waiting} items=${m.learned.waiting} app=${app} /></div>`}
    ${!m.pending && !m.failed && !m.clarification && html`<div class="msg-meta">
      ${used.length > 0 && html`<span class="used">${used.slice(0, 3).map((r) => html`<${Dot} key=${r.memory_id} kind=${r.kind} />`)} Used ${plural(used.length, "memory", "memories")}</span>`}
      ${tools.length > 0 && html`<span>${tools.join(", ").replace(/^./, (c) => c.toUpperCase())}</span>`}
      ${m.halted && html`<span>Stopped</span>`}
      ${!m.stopped && html`<button type="button" class="text-btn" onClick=${copy}>${copied ? "Copied" : "Copy"}</button>`}
    </div>`}
  </div>`;
}

const BLANK = /\{[^{}\n]+\}/g;

function Composer({ app, chat, draft, setDraft, inputRef }) {
  useLayoutEffect(() => {
    const el = inputRef.current;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 220)}px`;
  }, [draft]);
  const submit = () => { if (draft.trim() && !chat.busy) { app.send(draft.trim()); setDraft(""); } };
  const locked = chat.messages.length > 0;
  const [at, setAt] = useState(0), [closed, setClosed] = useState(false);
  const slash = !closed && /^\/[^\n]*$/.test(draft) ? app.commands.filter((c) => c.label.toLowerCase().includes(draft.slice(1).trim().toLowerCase())) : [];
  const choose = (c) => { setDraft(""); setAt(0); app.runPrompt(c.prompt); };
  /** Move the selection to the next {blank} that still needs filling in. */
  const nextBlank = () => {
    const el = inputRef.current, spots = [...el.value.matchAll(BLANK)];
    const spot = spots.find((s) => s.index >= el.selectionEnd) || spots[0];
    if (spot) el.setSelectionRange(spot.index, spot.index + spot[0].length);
    return !!spot;
  };
  const key = (e) => {
    if (slash.length) {
      const step = { ArrowDown: 1, ArrowUp: -1 }[e.key];
      if (step) { e.preventDefault(); setAt((Math.min(at, slash.length - 1) + step + slash.length) % slash.length); return; }
      if (e.key === "Escape") { setClosed(true); return; }
      if (e.key === "Tab" || (e.key === "Enter" && !e.shiftKey)) { e.preventDefault(); choose(slash[Math.min(at, slash.length - 1)]); return; }
    }
    if (e.key === "Tab" && !e.shiftKey && nextBlank()) { e.preventDefault(); return; }
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); submit(); }
  };
  return html`<form class=${cx("composer", chat.guest && "is-private")} onSubmit=${(e) => { e.preventDefault(); submit(); }}>
    ${slash.length > 0 && html`<ul class="slash" role="listbox" aria-label="Shortcuts">${slash.map((c, i) => html`<li key=${c.label} role="option" aria-selected=${i === at}><button type="button" tabindex="-1" class=${cx(i === Math.min(at, slash.length - 1) && "is-on")} onPointerMove=${() => setAt(i)} onClick=${() => choose(c)}><${Icon} name=${c.mine ? "bolt" : "chat"} size=${18} /><span>${c.label}</span>${c.prompt !== c.label && html`<small>${c.prompt}</small>`}</button></li>`)}</ul>`}
    <textarea id="message" ref=${inputRef} rows="1" maxlength="8000" value=${draft} aria-label="Message"
      placeholder=${chat.guest ? "Private chat: nothing here is remembered" : `Message ${app.prefs.assistant_name}, or type / for shortcuts`}
      onInput=${(e) => { setDraft(e.target.value); setClosed(false); setAt(0); }} onKeyDown=${key}></textarea>
    <div class="composer-row">
      ${!locked || chat.guest ? html`<button type="button" class=${cx("private-toggle", chat.guest && "is-on")} aria-pressed=${chat.guest} disabled=${locked}
        title=${locked ? "This chat can't see or save memories" : "Chat without using or saving memories"} onClick=${() => app.setGuest(!chat.guest)}>
        <${Icon} name="lock" size=${16} /> Private chat</button>` : html`<span></span>`}
      ${app.model && html`<button type="button" class="model-chip" title="The model that writes the replies. Click to change it." aria-label=${`Language model: ${modelName(app.model)}`} onClick=${() => app.go("settings/model")}>
        <${Icon} name="chip" size=${15} /><span>${modelName(app.model)}</span></button>`}
      ${chat.busy && chat.messages.at(-1)?.pending ? html`<button type="button" class="send" aria-label="Stop" title="Stop" onClick=${app.stop}><${Icon} name="stop" /></button>`
        : html`<button type="submit" class="send" aria-label="Send" title="Send" disabled=${!draft.trim() || chat.busy}><${Icon} name="send" /></button>`}
    </div>
  </form>`;
}

/** What a guest should know about where their words go, and how to leave the sample data behind. */
function GuestNote({ app, fresh }) {
  const link = (label, run) => html`<button type="button" class="text-btn" onClick=${run}>${label}</button>`;
  const { model } = app;
  return html`<div class="demo-note"><p>${app.sampled ? "You're looking around with made-up sample data. " : "You're a guest. "}${app.guest && "Other visitors can't see what you save here, and it's erased after a day away" + (app.accounts ? ". " : " or when the server restarts. ")}
      ${app.guest && model.generative && `Messages go to ${model.own_key ? "the provider you connected" : "an AI provider"}, so don't enter anything private.`}</p>
    <div class="row wrap">${app.guest && app.accounts && link("Create an account to keep it", () => app.openAccount("up"))}
      ${app.sampled ? link("Clear the sample data", app.clearSamples) : fresh && link("Look around with sample data", app.addSamples)}
      ${app.guest && !model.own_key && link("Use your own API key", () => app.go("settings/model"))}</div></div>`;
}

function Welcome({ app, setDraft, focus }) {
  const { memories, links } = app.map, secret = app.chat.guest;
  const name = app.callName.split(" ")[0], fresh = memories.length === 0;
  const start = (text) => { setDraft(text); focus(); };
  const ideas = fresh
    ? [["Share what you enjoy", "I love "], ["Set a goal", "I'm trying to "], ["Choose how I reply", "Keep your answers "]]
    : (app.tune?.gaps || []).slice(0, app.prefs.shortcuts.length ? 1 : 2).map((g) => [g.question.split(/(?<=\?)/)[0], g.starter]);
  const [title, about] = secret ? ["This one stays between us.", "Nothing in a private chat is saved, and I won't use what I know about you."]
    : fresh ? ["What should I call you?", `I'm ${app.prefs.assistant_name}. I learn as you talk and use it in every later chat. You can see, change or erase all of it.`]
    : [name ? `Good to see you, ${name}.` : "Good to see you.", memories.length < 3 ? "Tell me about yourself as we go, and I'll use it in every later chat."
      : `I have ${memories.length} memories to draw on. Ask me anything, or pick up from here.`];
  return html`<div class="welcome"><div class="welcome-text">
    <h1>${title}</h1>
    <p>${about}</p>
    ${fresh && !secret && html`<${NameForm} app=${app} action="Continue" large />`}
    <div class="starters">
      ${!fresh && html`<button type="button" onClick=${() => app.send("Plan my day")}>Plan my day</button>
        ${!secret && html`<button type="button" onClick=${() => app.send("What do you remember about me?")}>What do you remember about me?</button>`}
        <button type="button" onClick=${() => start("Remind me to ")}>Remind me to…</button>`}
      ${app.prefs.shortcuts.slice(0, 5).map((s) => html`<button type="button" key=${`mine-${s.label}`} class="mine" onClick=${() => app.runPrompt(s.prompt)}><${Icon} name="bolt" size=${16} />${s.label}</button>`)}
      ${!secret && ideas.map(([label, text]) => html`<button type="button" key=${label} onClick=${() => start(text)}>${label}</button>`)}
    </div>
    ${(app.guest || app.sampled) && app.model && html`<${GuestNote} app=${app} fresh=${fresh} />`}</div>
    <${Ring} memories=${secret ? [] : memories} links=${links} onSelect=${(id) => app.openMemory(id)}
      caption=${secret ? html`<strong>Private</strong><span>memory is off</span>` : fresh ? html`<span>Each thing I learn becomes a point on this ring</span>` : null} />
  </div>`;
}

/** One thing worth knowing at a time. Answering it in the chat adds a point to the ring. */
function AskMe({ app, start }) {
  const gap = app.tune?.gaps[0];
  const [skipping, setSkipping] = useState(false);
  if (!gap) return null;
  const skip = async () => { setSkipping(true); await app.act(() => api.dismiss(app.user.id, gap.id)); setSkipping(false); };
  return html`<section class="ask-me" key=${gap.id}><h2>Help me know you</h2><p>${gap.question}</p>
    <div class="row"><${Button} kind="outline" onClick=${() => start(app.prefs.learning === "explicit" && !/^Remember/.test(gap.starter) ? `Remember that ${gap.starter.replace(/^(?!I\b)./, (c) => c.toLowerCase())}` : gap.starter)}>Answer<//>
      <${Button} disabled=${skipping} onClick=${skip}>Skip<//></div></section>`;
}

const PEEK = 5;

function Aside({ app, chat, start }) {
  const [picked, setPicked] = useState(null);
  const turn = [...chat.messages].reverse().find((m) => m.role === "bot");
  const recalled = turn?.recalled || [];
  useEffect(() => { setPicked(null); }, [turn?.id, recalled.length]);
  const kinds = chat.guest ? [] : Object.keys(KINDS).map((k) => [k, app.map.memories.filter((m) => kindOf(m.kind) === KINDS[k])]).filter(([, list]) => list.length);
  const peek = kinds.find(([k]) => k === picked)?.[1];
  const lit = peek ? new Map(peek.map((m) => [m.memory_id, 0.3]))
    : recalled.length ? new Map(recalled.map((r) => [r.memory_id, Math.max(0.15, Math.min(1, r.score || 0.3))])) : null;
  const list = (items) => html`<ul class="recalled">${items.map((r) => html`<li key=${r.memory_id}><button type="button" onClick=${() => app.openMemory(r.memory_id)}>
    <${Dot} kind=${r.kind} /><span>${readable(r.value)}${r.reasons && html`<small>${REASONS[r.reasons[0]] || kindOf(r.kind).one}</small>`}</span></button></li>`)}</ul>`;
  return html`<aside class="aside" aria-label="Memory in this chat">
    <${Ring} compact memories=${chat.guest ? [] : app.map.memories} links=${lit ? [] : app.map.links} lit=${lit}
      onSelect=${(id) => app.openMemory(id)}
      caption=${chat.guest ? html`<strong>Private</strong><span>memory is off</span>` : peek ? html`<b>${peek.length}</b><span>${KINDS[picked].label}</span>` : lit ? html`<b>${recalled.length}</b><span>recalled</span>` : null} />
    ${chat.guest ? html`<p class="muted">This chat can't see your memories, and nothing in it will be saved.</p>`
      : html`
        ${kinds.length > 0 && html`<div class="legend" role="group" aria-label="Show one kind of memory">${kinds.map(([k, items]) => html`<button type="button" key=${k} aria-pressed=${picked === k} class=${cx(picked === k && "is-on")}
          onClick=${() => setPicked(picked === k ? null : k)}><${Dot} kind=${k} />${KINDS[k].label} <span class="muted">${items.length}</span></button>`)}</div>`}
        ${peek ? html`${list(peek.slice(0, PEEK))}${peek.length > PEEK && html`<button type="button" class="text-btn" onClick=${() => app.go("memory")}>See all ${peek.length}</button>`}`
          : recalled.length ? html`<h2>Brought to mind</h2>${list(recalled)}`
          : html`<p class="muted">${kinds.length ? "When a memory helps with a reply, it lights up here." : "Each thing I learn becomes a point on this ring."}</p>`}
        ${chat.saving && html`<${AskMe} app=${app} start=${start} />`}`}
  </aside>`;
}

export function ChatView({ app }) {
  const { chat } = app;
  const [draft, setDraft] = useState("");
  const [confirmStop, setConfirmStop] = useState(false);
  const input = useRef(), end = useRef(), pane = useRef(), following = useRef(true);
  const count = chat.messages.length, lastMessage = chat.messages[count - 1];
  useEffect(() => { following.current = true; end.current?.scrollIntoView({ block: "end" }); }, [count]);
  // Keep up with a reply as it grows, unless the person has scrolled up to read.
  useLayoutEffect(() => { if (following.current) end.current?.scrollIntoView({ block: "end" }); }, [lastMessage?.text, lastMessage?.pending, lastMessage?.learned]);
  const onScroll = () => { const el = pane.current; following.current = el.scrollHeight - el.scrollTop - el.clientHeight < 40; };
  useEffect(() => { if (matchMedia("(min-width: 900px)").matches) (document.getElementById("your-name") || input.current)?.focus(); }, [chat.key]);
  useEffect(() => { if (app.draft) { setDraft(app.draft); app.setDraft(""); focus(); } }, [app.draft]);
  const focus = () => requestAnimationFrame(() => {
    const el = input.current, blank = el.value.match(/\{[^{}\n]+\}/), end = el.value.length;
    el.focus();
    el.setSelectionRange(blank ? blank.index : end, blank ? blank.index + blank[0].length : end);
  });
  /** Begin a message for the person to finish, after anything they have already typed. */
  const start = (text) => { setDraft((d) => (d.trim() ? `${d.trimEnd()}\n${text}` : text)); focus(); };
  const composer = html`<${Composer} app=${app} chat=${chat} draft=${draft} setDraft=${setDraft} inputRef=${input} />`;
  return html`<div class=${cx("chat", !count && "is-new")}>
    <section class="chat-main" aria-label="Conversation">
      ${chat.threadId && !chat.guest && count > 0 && html`<header class="chat-bar">
        ${chat.saving ? html`<${Button} icon="lock" onClick=${() => setConfirmStop(true)}>Make off the record<//>`
          : html`<span class="muted"><${Icon} name="lock" size=${16} /> Off the record: nothing here is saved</span>`}
      </header>`}
      <div ref=${pane} class=${cx("chat-scroll", !count && "is-empty")} onScroll=${onScroll}>
        ${count ? html`<div class="messages" aria-live="polite">
            ${chat.messages.map((m, i) => html`<${Message} key=${m.id} m=${m} app=${app} last=${i === count - 1} onPick=${(answer, label) => app.send(answer, label)} />`)}
            <div ref=${end} class="chat-end"></div>
          </div>` : app.ready && html`<${Welcome} app=${app} setDraft=${setDraft} focus=${focus} />`}
      </div>
      ${composer}
    </section>
    ${count > 0 && html`<${Aside} app=${app} chat=${chat} start=${start} />`}
    ${confirmStop && html`<${Confirm} title="Make this chat off the record?" action="Make off the record"
      body="Nothing more will be saved from it, and anything already learned here will be forgotten, including tasks added in this chat."
      onConfirm=${app.stopSaving} onClose=${() => setConfirmStop(false)} />`}
  </div>`;
}

export { STEPS, TOOLS };
