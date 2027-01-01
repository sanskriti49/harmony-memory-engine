import { html, useMemo } from "./lib.js";

/** A small Markdown subset rendered to elements, never to an HTML string, so replies can't inject markup. */
const INLINE = /(`[^`\n]+`)|\*\*(.+?)\*\*|__(.+?)__|(?<![\w*])\*([^*\n]+)\*(?![\w*])|\[([^\]\n]+)\]\((https?:\/\/[^\s)]+)\)/g;

function inline(text) {
  const out = [];
  let last = 0;
  for (const m of text.matchAll(INLINE)) {
    if (m.index > last) out.push(text.slice(last, m.index));
    if (m[1]) out.push(html`<code>${m[1].slice(1, -1)}</code>`);
    else if (m[2] || m[3]) out.push(html`<strong>${inline(m[2] || m[3])}</strong>`);
    else if (m[4]) out.push(html`<em>${inline(m[4])}</em>`);
    else out.push(html`<a href=${m[6]} target="_blank" rel="noreferrer noopener">${m[5]}</a>`);
    last = m.index + m[0].length;
  }
  if (last < text.length) out.push(text.slice(last));
  return out;
}

const cells = (row) => row.trim().replace(/^\||\|$/g, "").split("|").map((c) => c.trim());
const BULLET = /^\s*[-*+]\s+(.*)$/, NUMBER = /^\s*\d+[.)]\s+(.*)$/;

/** While a reply is being written its last line may stop inside bold text, code or a link. Close it, so the marks don't flash up. */
function closed(text) {
  const at = text.lastIndexOf("\n") + 1, inCode = (text.match(/^\s*```/gm) || []).length % 2;
  if (inCode) return text;
  let line = text.slice(at).replace(/\[([^\]\n]+)\]\([^)\s]*$/, "$1").replace(/(?<!\*)\*$/, "");
  for (const mark of ["`", "**"]) if (line.split(mark).length % 2 === 0) line = line.endsWith(mark) ? line.slice(0, -mark.length) : line.trimEnd() + mark;
  return text.slice(0, at) + line;
}

/** Unchanged messages keep their elements, so a long chat stays quick while the newest reply grows. */
export function Markdown({ text, writing }) {
  return useMemo(() => blocksOf(writing ? closed(text) : text), [text, writing]);
}

function blocksOf(text) {
  const lines = String(text || "").split("\n");
  const blocks = [];
  let i = 0;
  const collect = (pattern) => {
    const items = [];
    while (i < lines.length) {
      const m = lines[i].match(pattern);
      if (m) items.push(m[1]);
      else if (items.length && /^\s{2,}\S/.test(lines[i])) items[items.length - 1] += ` ${lines[i].trim()}`;
      else break;
      i += 1;
    }
    return items.map((item) => html`<li>${inline(item)}</li>`);
  };
  while (i < lines.length) {
    const line = lines[i];
    if (!line.trim()) { i += 1; continue; }
    if (line.trim().startsWith("```")) {
      const code = [];
      for (i += 1; i < lines.length && !lines[i].trim().startsWith("```"); i += 1) code.push(lines[i]);
      i += 1;
      blocks.push(html`<pre><code>${code.join("\n")}</code></pre>`);
      continue;
    }
    const heading = line.match(/^#{1,6}\s+(.*)$/);
    if (heading) { blocks.push(html`<h3>${inline(heading[1])}</h3>`); i += 1; continue; }
    if (BULLET.test(line)) { blocks.push(html`<ul>${collect(BULLET)}</ul>`); continue; }
    if (NUMBER.test(line)) { blocks.push(html`<ol>${collect(NUMBER)}</ol>`); continue; }
    if (line.includes("|") && /^\s*\|?[\s:|-]+\|?\s*$/.test(lines[i + 1] || "") && lines[i + 1].includes("-")) {
      const head = cells(line), rows = [];
      for (i += 2; i < lines.length && lines[i].includes("|"); i += 1) rows.push(cells(lines[i]));
      blocks.push(html`<div class="scroll-x"><table><thead><tr>${head.map((c) => html`<th>${inline(c)}</th>`)}</tr></thead>
        <tbody>${rows.map((r) => html`<tr>${r.map((c) => html`<td>${inline(c)}</td>`)}</tr>`)}</tbody></table></div>`);
      continue;
    }
    const para = [];
    while (i < lines.length && lines[i].trim() && !BULLET.test(lines[i]) && !NUMBER.test(lines[i])
           && !/^(#{1,6}\s|\s*```)/.test(lines[i])) para.push(lines[i++]);
    blocks.push(html`<p>${para.flatMap((l, n) => (n ? [html`<br />`, ...inline(l)] : inline(l)))}</p>`);
  }
  return html`<div class="prose">${blocks}</div>`;
}
