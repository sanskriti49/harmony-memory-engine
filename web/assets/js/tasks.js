import { html, useState, REPEATS, Icon, cx, dayLabel, daysFromToday, isoDay, lastDay, readable } from "./lib.js";
import { api } from "./api.js";
import { clock } from "./reminders.js";
import { Button, Dot, IconButton } from "./ui.js";

const GROUPS = [
  ["Overdue", (n) => n < 0], ["Today", (n) => n === 0], ["Next 7 days", (n) => n > 0 && n <= 7], ["Later", (n) => n > 7],
];

function Task({ task, app }) {
  const done = task.status === "done";
  const [editing, setEditing] = useState(false);
  const [title, setTitle] = useState(task.title);
  const edit = (changes) => app.act(() => api.editTask(app.user.id, task.task_id, changes), null, "tasks");
  const rename = () => { setEditing(false); const t = title.trim(); if (t && t !== task.title) edit({ title: t }); else setTitle(task.title); };
  const late = !done && task.due_on && daysFromToday(task.due_on) < 0;
  return html`<li class=${cx("task", done && "is-done")}>
    <button type="button" class="tick" role="checkbox" aria-checked=${done} aria-label=${`${done ? "Reopen" : "Finish"}: ${task.title}`} onClick=${() => (done ? edit({ status: "open" }) : app.finishTask(task))}>${done && html`<${Icon} name="check" size=${16} />`}</button>
    ${editing ? html`<input class="task-edit" aria-label="Task title" maxlength="240" value=${title} ref=${(el) => el && document.activeElement !== el && el.focus()} onInput=${(e) => setTitle(e.target.value)}
        onBlur=${rename} onKeyDown=${(e) => { if (e.key === "Enter") rename(); if (e.key === "Escape") { setTitle(task.title); setEditing(false); } }} />`
      : html`<button type="button" class="task-title" disabled=${done} title="Rename" onClick=${() => setEditing(true)}>${task.title}</button>`}
    ${!done && html`<label class=${cx("due", late && "is-late")}>${late && html`<${Icon} name="tasks" size=${14} />`}${task.due_on ? `${late ? "Was due " : ""}${dayLabel(task.due_on)}` : "Set date"}
      <input type="date" aria-label=${`Due date for ${task.title}`} value=${task.due_on || ""} onClick=${(e) => e.target.showPicker?.()} onChange=${(e) => edit({ due_on: e.target.value || null })} /></label>
      ${task.due_on && html`<label class=${cx("due", !task.due_time && "is-faint")} title="Time"><${Icon} name="clock" size=${15} />${task.due_time && clock(task.due_time)}
        <input type="time" aria-label=${`Time for ${task.title}`} value=${task.due_time || ""} onClick=${(e) => e.target.showPicker?.()} onBlur=${(e) => { if (e.target.value !== (task.due_time || "")) edit({ due_time: e.target.value || null }); }} /></label>`}
      <label class=${cx("due", !task.repeats && "is-faint")} title="Repeat"><${Icon} name="repeat" size=${15} />${task.repeats && html`<span class="due-text">${REPEATS[task.repeats]}</span>`}
        <select aria-label=${`Repeat ${task.title}`} value=${task.repeats || ""} onChange=${(e) => edit({ repeats: e.target.value || null, ...(e.target.value && !task.due_on ? { due_on: isoDay() } : {}) })}><option value="">Doesn't repeat</option>${Object.entries(REPEATS).map(([id, name]) => html`<option value=${id}>${name}</option>`)}</select></label>`}
    <${IconButton} icon="trash" label=${`Delete ${task.title}`} onClick=${() => app.act(() => api.deleteTask(app.user.id, task.task_id), null, "tasks")} />
  </li>`;
}

export function TasksView({ app }) {
  const [title, setTitle] = useState("");
  const [showDone, setShowDone] = useState(false);
  const open = app.tasks.filter((t) => t.status === "open"), done = app.tasks.filter((t) => t.status === "done");
  const groups = GROUPS.map(([name, test]) => [name, open.filter((t) => t.due_on && test(daysFromToday(t.due_on)))]);
  groups.push(["No date", open.filter((t) => !t.due_on)]);
  const dated = app.map.memories.filter((m) => m.expires_at).sort((a, b) => a.expires_at.localeCompare(b.expires_at));
  const add = async (e) => {
    e.preventDefault();
    if (title.trim() && await app.act(() => api.addTask(app.user.id, { title: title.trim(), today: isoDay() }), null, "tasks")) setTitle("");
  };
  return html`<div class="page page-narrow">
    <header class="page-head"><h1>Tasks</h1><${Button} kind="outline" onClick=${() => { app.go("chat"); app.send("Plan my day"); }} disabled=${app.chat.busy}>Plan my day<//></header>
    <form class="add-task" onSubmit=${add}><input id="new-task" maxlength="240" aria-label="New task" placeholder="Water the plants every Monday at 8am" value=${title} onInput=${(e) => setTitle(e.target.value)} />
      <${Button} kind="primary" type="submit" disabled=${!title.trim()}>Add<//></form>
    ${groups.filter(([, items]) => items.length).map(([name, items]) => html`<section key=${name} class="task-group"><h2>${name}</h2><ul>${items.map((t) => html`<${Task} key=${t.task_id} task=${t} app=${app} />`)}</ul></section>`)}
    ${open.some((t) => t.due_on) && app.notifications.works && !app.notifications.on && html`<p class="hint-box">Reminders show here while Harmony is open. <button type="button" class="text-btn" onClick=${() => app.go("settings/reminders")}>Get notifications too</button></p>`}
    ${!open.length && app.ready && html`<div class="empty"><h3>Nothing to do</h3><p>Add a task here, or say “remind me to…” in any chat.</p></div>`}
    ${dated.length > 0 && html`<section class="task-group"><h2>Dates I'm keeping in mind</h2><ul class="dated">${dated.map((m) => html`<li key=${m.memory_id}><button type="button" onClick=${() => app.openMemory(m.memory_id)}><${Dot} kind=${m.kind} /><span>${readable(m.value)}</span><small>${dayLabel(lastDay(m.expires_at))}</small></button></li>`)}</ul></section>`}
    ${done.length > 0 && html`<section class="task-group"><button type="button" class="text-btn" aria-expanded=${showDone} onClick=${() => setShowDone(!showDone)}>${showDone ? "Hide" : "Show"} ${done.length} finished</button>
      ${showDone && html`<ul>${done.map((t) => html`<${Task} key=${t.task_id} task=${t} app=${app} />`)}</ul>`}</section>`}
  </div>`;
}
