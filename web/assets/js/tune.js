import { html, useEffect, useState, ago, plural, readable } from "./lib.js";
import { api } from "./api.js";
import { Button, Dot } from "./ui.js";

function Suggestion({ s, app }) {
  const [busy, setBusy] = useState(false);
  const run = async (fn, message) => { setBusy(true); await app.act(fn, message); setBusy(false); };
  const memories = s.memories.slice(0, 5);
  return html`<li class="suggestion">
    <div><h2>${s.title}</h2><p class="muted">${s.detail}</p></div>
    <ul class="suggestion-memories">${memories.map((m) => html`<li key=${m.memory_id}><${Dot} kind=${m.kind} /><span>${readable(m.value)}<small>${ago(m.updated_at)}</small></span></li>`)}
      ${s.memories.length > 5 && html`<li class="muted">and ${s.memories.length - 5} more</li>`}</ul>
    <footer class="row wrap">
      ${s.actions.map((a, i) => html`<${Button} key=${a.label} kind=${i === 0 && s.type !== "conflict" ? "primary" : "outline"} disabled=${busy}
        onClick=${() => run(() => api.applyTuneUp(app.user.id, { op: a.op, targets: a.targets, value: a.value }), "Done")}>${a.label}<//>`)}
      <${Button} disabled=${busy} onClick=${() => run(() => api.dismiss(app.user.id, s.id))}>Leave as is<//>
    </footer>
  </li>`;
}

export function Waiting({ items, app }) {
  const [gone, setGone] = useState({});
  const decide = async (w, keep) => { if (await app.review(w.id, keep)) setGone((g) => ({ ...g, [w.id]: keep ? "Kept" : "Skipped" })); };
  return html`<ul class="waiting">${items.map((w) => html`<li key=${w.id}><${Dot} kind=${w.kind} /><span class="switch-text">${w.op === "removed" ? `Forget: ${readable(w.value)}` : readable(w.value)}${w.previous && html`<small>Instead of: ${readable(w.previous)}</small>`}</span>
    ${gone[w.id] ? html`<small>${gone[w.id]}</small>` : html`<div class="row"><${Button} kind="outline" onClick=${() => decide(w, true)}>${w.op === "removed" ? "Forget" : "Keep"}<//><${Button} onClick=${() => decide(w, false)}>Skip<//></div>`}</li>`)}</ul>`;
}

export function TuneView({ app }) {
  const { tune } = app;
  useEffect(() => { app.refreshTune(); }, []);
  return html`<div class="page page-narrow">
    <header class="page-head"><h1>Tune-up</h1><${Button} kind="outline" disabled=${app.tuning} onClick=${app.refreshTune}>${app.tuning ? "Checking…" : "Check again"}<//></header>
    <p class="lede">I look for memories that repeat, clash or have gone stale. Nothing changes until you say so.</p>
    ${tune?.waiting.length > 0 && html`<section class="waiting-group"><h2>Shall I keep these?</h2><${Waiting} items=${tune.waiting} app=${app} /></section>`}
    ${tune && (tune.suggestions.length ? html`<ul class="suggestions">${tune.suggestions.map((s) => html`<${Suggestion} key=${s.id} s=${s} app=${app} />`)}</ul>`
      : html`<div class="empty"><h3>All in tune</h3><p>${tune.reviewed ? `${plural(tune.reviewed, "memory", "memories")} checked, nothing to fix.` : "There's nothing to check yet."}</p></div>`)}
    ${tune?.gaps.length > 0 && html`<section class="gaps"><h2>Worth telling me</h2><ul>${tune.gaps.map((g) => html`<li key=${g.id}>
      <span>${g.question}</span><div class="row"><${Button} kind="outline" onClick=${() => app.compose(g.starter)}>Answer<//><${Button} onClick=${() => app.act(() => api.dismiss(app.user.id, g.id))}>Skip<//></div></li>`)}</ul></section>`}
  </div>`;
}
