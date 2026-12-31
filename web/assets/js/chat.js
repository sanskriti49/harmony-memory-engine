import { html, useEffect, useLayoutEffect, useRef, useState, Icon, cx, plural, readable, kindOf } from "./lib.js";
import { Markdown } from "./markdown.js";
import { Ring } from "./ring.js";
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
    <${Button} disabled=${disabled} onClick=${() => onPick("all", "All of them")}>All of them<//>
    <${Button} disabled=${disabled} onClick=${() => onPick("none", "None of them")}>None<//>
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
  return html`<div class=${cx("msg msg-bot", m.failed && "is-failed")}>
    ${m.pending ? html`<p class="working" role="status"><span class="pulse"></span>${m.status || "Thinking"}…</p>` : html`<${Markdown} text=${asking ? "Which of these should I forget?" : m.text} />`}
    ${asking && html`<${Clarify} options=${m.clarification.options} onPick=${onPick} />`}
    ${m.failed && html`<${Button} kind="outline" onClick=${m.retry}>Try again<//>`}
    <${Learned} learned=${m.learned} app=${app} />
    ${!m.pending && !m.failed && !m.clarification && html`<div class="msg-meta">
      ${used.length > 0 && html`<span class="used">${used.slice(0, 3).map((r) => html`<${Dot} key=${r.memory_id} kind=${r.kind} />`)} Used ${plural(used.length, "memory", "memories")}</span>`}
      ${tools.length > 0 && html`<span>${tools.join(", ").replace(/^./, (c) => c.toUpperCase())}</span>`}
      <button type="button" class="text-btn" onClick=${copy}>${copied ? "Copied" : "Copy"}</button>
    </div>`}
  </div>`;
}

function Composer({ app, chat, draft, setDraft, inputRef }) {
  useLayoutEffect(() => {
    const el = inputRef.current;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 220)}px`;
  }, [draft]);
  const submit = () => { if (draft.trim() && !chat.busy) { app.send(draft.trim()); setDraft(""); } };
  const locked = chat.messages.length > 0;
  return html`<form class=${cx("composer", chat.guest && "is-private")} onSubmit=${(e) => { e.preventDefault(); submit(); }}>
    <textarea id="message" ref=${inputRef} rows="1" maxlength="8000" value=${draft} aria-label="Message"
      placeholder=${chat.guest ? "Private chat: nothing here is remembered" : "Message Harmony"}
      onInput=${(e) => setDraft(e.target.value)}
      onKeyDown=${(e) => { if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); submit(); } }}></textarea>
    <div class="composer-row">
      ${!locked || chat.guest ? html`<button type="button" class=${cx("private-toggle", chat.guest && "is-on")} aria-pressed=${chat.guest} disabled=${locked}
        title=${locked ? "This chat can't see or save memories" : "Chat without using or saving memories"} onClick=${() => app.setGuest(!chat.guest)}>
        <${Icon} name="lock" size=${16} /> Private chat</button>` : html`<span></span>`}
      <button type="submit" class="send" aria-label="Send" disabled=${!draft.trim() || chat.busy}><${Icon} name="send" /></button>
    </div>
  </form>`;
}

function Welcome({ app, setDraft, focus }) {
  const { memories, links } = app.map;
  const name = memories.find((m) => m.key === "identity.name")?.value.match(/is\s+(\S+)/)?.[1];
  const fresh = memories.length === 0;
  const start = (text) => { setDraft(text); focus(); };
  const ideas = fresh
    ? [["Introduce yourself", "My name is "], ["Share what you enjoy", "I love "], ["Set a goal", "I'm trying to "], ["Choose how I reply", "Keep your answers "]]
    : (app.tune?.gaps || []).slice(0, 2).map((g) => [g.question.split(".")[0], g.starter]);
  return html`<div class="welcome"><div class="welcome-text">
    <h1>${fresh ? "Tell me something worth remembering." : name ? `Good to see you, ${name}.` : "Good to see you."}</h1>
    <p>${fresh ? "Harmony learns as you talk and uses it in every later chat. You can see, change or erase all of it."
      : `I have ${plural(memories.length, "memory", "memories")} to draw on. Ask me anything, or pick up from here.`}</p>
    <div class="starters">
      ${!fresh && html`<button type="button" onClick=${() => app.send("Plan my day")}>Plan my day</button>
        <button type="button" onClick=${() => app.send("What do you remember about me?")}>What do you remember about me?</button>
        <button type="button" onClick=${() => start("Remind me to ")}>Remind me to…</button>`}
      ${ideas.map(([label, text]) => html`<button type="button" key=${label} onClick=${() => start(text)}>${label}</button>`)}
    </div></div>
    <${Ring} memories=${app.chat.guest ? [] : memories} links=${links} onSelect=${(id) => app.openMemory(id)}
      caption=${app.chat.guest ? html`<strong>Private</strong><span>memory is off</span>` : fresh ? html`<span>Each thing I learn becomes a point on this ring</span>` : null} />
  </div>`;
}

function Aside({ app, chat }) {
  const turn = [...chat.messages].reverse().find((m) => m.role === "bot");
  const recalled = turn?.recalled || [];
  const lit = recalled.length ? new Map(recalled.map((r) => [r.memory_id, Math.max(0.15, Math.min(1, r.score || 0.3))])) : null;
  return html`<aside class="aside" aria-label="Memory in this chat">
    <${Ring} compact memories=${chat.guest ? [] : app.map.memories} links=${lit ? [] : app.map.links} lit=${lit}
      onSelect=${(id) => app.openMemory(id)}
      caption=${chat.guest ? html`<strong>Private</strong><span>memory is off</span>` : lit ? html`<b>${recalled.length}</b><span>recalled</span>` : null} />
    ${chat.guest ? html`<p class="muted">This chat can't see your memories, and nothing in it will be saved.</p>`
      : recalled.length ? html`<h2>Brought to mind</h2>
        <ul class="recalled">${recalled.map((r) => html`<li key=${r.memory_id}><button type="button" onClick=${() => app.openMemory(r.memory_id)}>
          <${Dot} kind=${r.kind} /><span>${readable(r.value)}<small>${REASONS[r.reasons?.[0]] || kindOf(r.kind).one}</small></span></button></li>`)}</ul>`
      : app.map.memories.length ? html`<p class="muted">When a memory helps with a reply, it lights up here.</p>`
      : html`<p class="muted">Each thing I learn becomes a point on this ring.</p>`}
  </aside>`;
}

export function ChatView({ app }) {
  const { chat } = app;
  const [draft, setDraft] = useState("");
  const [confirmStop, setConfirmStop] = useState(false);
  const input = useRef(), end = useRef();
  const count = chat.messages.length, lastMessage = chat.messages[count - 1];
  useEffect(() => { end.current?.scrollIntoView({ block: "end" }); }, [count, lastMessage?.pending, lastMessage?.learned]);
  useEffect(() => { if (matchMedia("(min-width: 900px)").matches) input.current?.focus(); }, [chat.key]);
  useEffect(() => { if (app.draft) { setDraft(app.draft); app.setDraft(""); input.current?.focus(); } }, [app.draft]);
  const focus = () => requestAnimationFrame(() => { const el = input.current; el.focus(); el.setSelectionRange(el.value.length, el.value.length); });
  const composer = html`<${Composer} app=${app} chat=${chat} draft=${draft} setDraft=${setDraft} inputRef=${input} />`;
  return html`<div class=${cx("chat", !count && "is-new")}>
    <section class="chat-main" aria-label="Conversation">
      ${chat.threadId && !chat.guest && count > 0 && html`<header class="chat-bar">
        ${chat.saving ? html`<${Button} icon="lock" onClick=${() => setConfirmStop(true)}>Make off the record<//>`
          : html`<span class="muted"><${Icon} name="lock" size=${16} /> Off the record: nothing here is saved</span>`}
      </header>`}
      <div class=${cx("chat-scroll", !count && "is-empty")}>
        ${count ? html`<div class="messages" aria-live="polite">
            ${chat.messages.map((m, i) => html`<${Message} key=${m.id} m=${m} app=${app} last=${i === count - 1} onPick=${(answer, label) => app.send(answer, label)} />`)}
            <div ref=${end} class="end"></div>
          </div>` : app.ready && html`<${Welcome} app=${app} setDraft=${setDraft} focus=${focus} />`}
      </div>
      ${composer}
    </section>
    ${count > 0 && html`<${Aside} app=${app} chat=${chat} />`}
    ${confirmStop && html`<${Confirm} title="Make this chat off the record?" action="Make off the record"
      body="Nothing more will be saved from it, and anything already learned here will be forgotten, including tasks added in this chat."
      onConfirm=${app.stopSaving} onClose=${() => setConfirmStop(false)} />`}
  </div>`;
}

export { STEPS, TOOLS };
