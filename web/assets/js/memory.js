import { html, useEffect, useMemo, useRef, useState, KINDS, Icon, ago, cx, dayLabel, isoDay, kindOf, lastDay, plural, readable } from "./lib.js";
import { api } from "./api.js";
import { Ring } from "./ring.js";
import { Button, Confirm, Dialog, Dot, Empty, IconButton } from "./ui.js";

function MemoryForm({ initial = {}, submitLabel, onSubmit, onCancel }) {
  const [value, setValue] = useState(initial.value || "");
  const [kind, setKind] = useState(initial.kind || "fact");
  const [when, setWhen] = useState(initial.applies_when === "always" ? "" : initial.applies_when || "");
  const [until, setUntil] = useState(initial.expires_at ? lastDay(initial.expires_at) : "");
  const [busy, setBusy] = useState(false);
  const submit = async (e) => {
    e.preventDefault();
    setBusy(true);
    await onSubmit({ value: value.trim(), kind, applies_when: when.trim() || (kind === "communication_preference" ? "always" : ""), expires_on: until || null });
    setBusy(false);
  };
  return html`<form class="form" onSubmit=${submit}>
    <label>What should be remembered?<textarea id="memory-value" rows="2" maxlength="240" required value=${value} onInput=${(e) => setValue(e.target.value)} placeholder="Prefers window seats"></textarea></label>
    <div class="form-pair">
      <label>Kind<select id="memory-kind" value=${kind} onChange=${(e) => setKind(e.target.value)}>
        ${Object.entries(KINDS).map(([k, v]) => html`<option value=${k}>${v.one}</option>`)}</select></label>
      <label>Forget after<input id="memory-until" type="date" min=${isoDay()} value=${until} onInput=${(e) => setUntil(e.target.value)} /></label>
    </div>
    <label>Only relevant for<input id="memory-when" maxlength="240" value=${when} onInput=${(e) => setWhen(e.target.value)} placeholder="Optional, such as booking travel" /></label>
    <footer class="row end"><${Button} onClick=${onCancel}>Cancel<//><${Button} kind="primary" type="submit" disabled=${busy || !value.trim()}>${submitLabel}<//></footer>
  </form>`;
}

function Detail({ app, memory, onClose, onPick }) {
  const [history, setHistory] = useState([]);
  const [editing, setEditing] = useState(false);
  const [confirming, setConfirming] = useState(false);
  useEffect(() => {
    setEditing(false); setHistory([]);
    let live = true;
    api.history(app.user.id, memory.memory_id).then((h) => live && setHistory(h.previous)).catch(() => {});
    return () => { live = false; };
  }, [memory.memory_id, memory.revision]);
  const root = useRef();
  useEffect(() => { root.current.scrollIntoView({ block: "nearest", behavior: "smooth" }); }, [memory.memory_id]);
  const related = app.map.links.filter((l) => l.source === memory.memory_id || l.target === memory.memory_id)
    .map((l) => app.map.memories.find((m) => m.memory_id === (l.source === memory.memory_id ? l.target : l.source))).filter(Boolean);
  const save = async (changes) => { if (await app.act(() => api.editMemory(app.user.id, memory.memory_id, { expected_revision: memory.revision, ...changes }), "Saved")) setEditing(false); };
  const origin = { manual: "You added this", import: "Imported", sample: "Sample data" }[memory.origin] || "Learned in a chat";
  return html`<section class="detail" ref=${root} aria-label="Memory details">
    <header class="row between"><span class="kind-tag"><${Dot} kind=${memory.kind} /> ${kindOf(memory.kind).one}</span><${IconButton} icon="close" label="Close details" onClick=${onClose} /></header>
    ${editing ? html`<${MemoryForm} initial=${memory} submitLabel="Save" onSubmit=${save} onCancel=${() => setEditing(false)} />` : html`
      <h2>${readable(memory.value)}</h2>
      <dl>
        <div><dt>${origin}</dt><dd>${ago(memory.created_at)}</dd></div>
        ${memory.revision > 1 && html`<div><dt>Last changed</dt><dd>${ago(memory.updated_at)}</dd></div>`}
        ${memory.applies_when && html`<div><dt>Used</dt><dd>${memory.applies_when === "always" ? "in every reply" : `for ${memory.applies_when}`}</dd></div>`}
        ${memory.expires_at && html`<div><dt>Forgotten after</dt><dd>${dayLabel(lastDay(memory.expires_at))}</dd></div>`}
      </dl>
      <div class="row"><${Button} kind="outline" icon="edit" onClick=${() => setEditing(true)}>Edit<//><${Button} icon="trash" onClick=${() => setConfirming(true)}>Forget<//></div>
      ${history.length > 0 && html`<h3>Before</h3><ul class="history">${history.map((h) => html`<li key=${h.revision}>
        <span>${readable(h.value)}<small>until ${ago(history.find((x) => x.revision === h.revision + 1)?.updated_at || memory.updated_at)}</small></span>
        <button type="button" class="text-btn" onClick=${() => save({ value: h.value })}>Restore</button></li>`)}</ul>`}
      ${related.length > 0 && html`<h3>Related</h3><ul class="related">${related.map((m) => html`<li key=${m.memory_id}><button type="button" onClick=${() => onPick(m.memory_id)}><${Dot} kind=${m.kind} />${readable(m.value)}</button></li>`)}</ul>`}`}
    ${confirming && html`<${Confirm} title="Forget this?" action="Forget"
      body=${`It's erased for good, along with earlier versions. ${app.prefs.save_chats
        ? "The chat it came from is cleared, and so are saved messages that mention it. Your other saved chats stay. If one says it in different words, delete that chat too."
        : "The text of your open chats is cleared too, so it can't be learned again from there."}`}
      onConfirm=${async () => { if (await app.forget(memory.memory_id)) onClose(); }} onClose=${() => setConfirming(false)} />`}
  </section>`;
}

function Passport({ app, onClose }) {
  const [data, setData] = useState(null);
  const [copied, setCopied] = useState(false);
  const file = useRef();
  useEffect(() => { api.passport(app.user.id).then(setData).catch((e) => { app.toast(e.message); onClose(); }); }, []);
  const download = () => {
    const url = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)], { type: "application/json" }));
    const a = Object.assign(document.createElement("a"), { href: url, download: `harmony-${isoDay()}.json` });
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  };
  const load = async (e) => {
    const picked = e.target.files[0];
    e.target.value = "";
    if (!picked) return;
    let memories;
    try { memories = JSON.parse(await picked.text()).memories; if (!Array.isArray(memories)) throw 0; } catch { app.toast("That isn't a Harmony backup file."); return; }
    const result = await app.act(() => api.importPassport(app.user.id, memories));
    if (result) {
      app.toast([`${plural(result.added, "memory", "memories")} added`, result.already_saved && `${result.already_saved} already saved`, result.not_allowed && `${result.not_allowed} too sensitive to store`].filter(Boolean).join(", "));
      onClose();
    }
  };
  return html`<${Dialog} title="Take your memory with you" onClose=${onClose} wide>
    <p>Paste this into any other assistant and it will know you too.</p>
    ${data && (data.brief ? html`<pre class="brief" tabindex="0">${data.brief}</pre>` : html`<p class="muted">There's nothing saved to share yet.</p>`)}
    <footer class="row wrap">
      <${Button} kind="primary" icon="copy" disabled=${!data?.brief} onClick=${async () => { try { await navigator.clipboard.writeText(data.brief); setCopied(true); } catch { app.toast("Couldn't copy. Select the text instead."); } }}>${copied ? "Copied" : "Copy text"}<//>
      <${Button} kind="outline" icon="download" disabled=${!data?.memories.length} onClick=${download}>Download backup<//>
      <${Button} onClick=${() => file.current.click()}>Restore a backup<//>
      <input ref=${file} id="passport-file" type="file" accept="application/json,.json" hidden onChange=${load} />
    </footer>
  <//>`;
}

export function MemoryView({ app }) {
  const { memories, links } = app.map;
  const [query, setQuery] = useState("");
  const [recall, setRecall] = useState(null);
  const [kind, setKind] = useState(null);
  const [adding, setAdding] = useState(false);
  const [passport, setPassport] = useState(false), [clearing, setClearing] = useState(false);
  const selected = memories.find((m) => m.memory_id === app.selected);
  const select = app.setSelected;

  useEffect(() => {
    const q = query.trim();
    if (!q) { setRecall(null); return undefined; }
    let live = true;
    const timer = setTimeout(() => api.recall(app.user.id, q).then((r) => live && setRecall(r)).catch((e) => live && app.toast(e.message)), 220);
    return () => { live = false; clearTimeout(timer); };
  }, [query, memories]);

  const scores = useMemo(() => recall && new Map(recall.results.map((r) => [r.memory_id, r])), [recall]);
  const lit = useMemo(() => {
    if (recall) return new Map(recall.results.filter((r) => r.recalled).map((r) => [r.memory_id, Math.min(1, r.score)]));
    return kind ? new Map(memories.filter((m) => kindOf(m.kind) === KINDS[kind]).map((m) => [m.memory_id, 0.1])) : null;
  }, [recall, kind, memories]);
  const counts = useMemo(() => Object.keys(KINDS).map((k) => [k, memories.filter((m) => kindOf(m.kind) === KINDS[k]).length]).filter(([, n]) => n), [memories]);
  const shown = memories.filter((m) => !kind || kindOf(m.kind) === KINDS[kind]);
  const list = scores ? [...shown].sort((a, b) => (scores.get(b.memory_id)?.score || 0) - (scores.get(a.memory_id)?.score || 0)) : shown;
  const recalledCount = recall?.results.filter((r) => r.recalled).length;

  if (app.ready && !memories.length) {
    return html`<div class="page"><header class="page-head"><h1>Memory</h1></header>
      <div class="memory-empty"><${Ring} memories=${[]} caption=${html`<strong>Nothing yet</strong>`} />
        <div><h2>Your memory starts empty.</h2><p>Chat about yourself and what matters appears here, or add something directly.</p>
          <div class="row wrap"><${Button} kind="primary" onClick=${() => app.go("chat")}>Start chatting<//><${Button} kind="outline" onClick=${() => setAdding(true)}>Add a memory<//><${Button} onClick=${() => setPassport(true)}>Restore a backup<//>
            ${app.guest && html`<${Button} onClick=${app.addSamples}>Look around with sample data<//>`}</div></div></div>
      ${adding && html`<${AddDialog} app=${app} onClose=${() => setAdding(false)} />`}${passport && html`<${Passport} app=${app} onClose=${() => setPassport(false)} />`}
    </div>`;
  }
  return html`<div class="page">
    <header class="page-head"><h1>Memory</h1>
      <div class="row wrap"><${Button} icon="trash" class="is-danger" onClick=${() => setClearing(true)}>Delete all<//><${Button} kind="outline" icon="download" onClick=${() => setPassport(true)}>Share or back up<//><${Button} kind="primary" icon="plus" onClick=${() => setAdding(true)}>Add<//></div></header>
    <div class="memory">
      <div class="memory-map">
        <${Ring} memories=${memories} links=${links} lit=${lit} selected=${selected?.memory_id} onSelect=${select}
          caption=${recall ? html`<b>${recalledCount}</b><span>would be recalled</span>` : kind ? html`<b>${shown.length}</b><span>${kindOf(kind).label}</span>` : null} />
        <div class="legend" role="group" aria-label="Filter by kind">
          ${counts.map(([k, n]) => html`<button type="button" key=${k} aria-pressed=${kind === k} class=${cx(kind === k && "is-on")} onClick=${() => setKind(kind === k ? null : k)}><${Dot} kind=${k} />${KINDS[k].label} <span class="muted">${n}</span></button>`)}
        </div>
      </div>
      <div class="memory-side">
        <label class="search"><${Icon} name="search" /><span class="sr">Try a message to see what it brings to mind</span>
          <input id="recall" type="search" maxlength="500" value=${query} placeholder="Try a message: what should I cook tonight?" onInput=${(e) => setQuery(e.target.value)} /></label>
        ${recall && html`<p class="muted recall-note">${recalledCount ? `${plural(recalledCount, "memory", "memories")} would shape the reply.` : "Nothing is close enough to be used."} Ranked by relevance.</p>`}
        <ul class="memory-list">
          ${list.map((m) => {
            const hit = scores?.get(m.memory_id);
            if (m === selected) return html`<li key=${m.memory_id} class="is-open"><${Detail} app=${app} memory=${selected} onClose=${() => select(null)} onPick=${select} /></li>`;
            return html`<li key=${m.memory_id}><button type="button" class=${cx(scores && !hit?.recalled && "is-faint")} onClick=${() => select(m.memory_id)}>
              <${Dot} kind=${m.kind} /><span class="memory-text">${readable(m.value)}<small>${m.expires_at ? `Until ${dayLabel(lastDay(m.expires_at))}` : m.applies_when && m.applies_when !== "always" ? `For ${m.applies_when}` : ago(m.updated_at)}</small></span>
              ${hit && html`<span class="score" title="Relevance ${Math.round(hit.score * 100)}%"><i style=${{ width: `${Math.min(100, hit.score * 100)}%` }}></i></span>`}</button></li>`;
          })}
        </ul>
        ${!list.length && app.ready && html`<${Empty} title="Nothing here">No memories of this kind yet.<//>`}
      </div>
    </div>
    ${adding && html`<${AddDialog} app=${app} onClose=${() => setAdding(false)} />`}
    ${passport && html`<${Passport} app=${app} onClose=${() => setPassport(false)} />`}
    ${clearing && html`<${Confirm} title="Delete all memories?" action="Delete all" body=${`This permanently deletes ${memories.length === 1 ? "your 1 memory" : `all ${memories.length} memories`}. ${app.prefs.save_chats ? "All your saved chats" : "Past chat messages"} are cleared too, so nothing can find its way back. Your tasks and settings stay.`}
      onConfirm=${app.forgetMemories} onClose=${() => setClearing(false)} />`}
  </div>`;
}

function AddDialog({ app, onClose }) {
  return html`<${Dialog} title="Add a memory" onClose=${onClose}>
    <${MemoryForm} submitLabel="Remember" onCancel=${onClose} onSubmit=${async (body) => {
      const saved = await app.act(() => api.addMemory(app.user.id, body), "Remembered");
      if (saved) { app.setSelected(saved.memory_id); onClose(); }
    }} />
  <//>`;
}
