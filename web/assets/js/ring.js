import { html, useMemo, useState, KINDS, kindOf, kindColor, readable, plural, cx } from "./lib.js";

const SIZE = 440, C = SIZE / 2, BAND = 200, RIM = 172;
const ORDER = Object.keys(KINDS);

const at = (radius, angle) => [C + radius * Math.sin(angle), C - radius * Math.cos(angle)];
const xy = (p) => `${p[0].toFixed(1)} ${p[1].toFixed(1)}`;

function arc(radius, from, to) {
  if (to - from >= Math.PI * 2 - 0.001) {
    return `M${xy(at(radius, 0))}A${radius} ${radius} 0 1 1 ${xy(at(radius, Math.PI))}A${radius} ${radius} 0 1 1 ${xy(at(radius, 0))}`;
  }
  return `M${xy(at(radius, from))}A${radius} ${radius} 0 ${to - from > Math.PI ? 1 : 0} 1 ${xy(at(radius, to))}`;
}

/** Each kind gets an arc sized by how many memories it holds; memories sit evenly along it. */
function layout(memories) {
  const groups = ORDER.map((kind) => ({
    kind, items: memories.filter((m) => kindOf(m.kind) === KINDS[kind]).sort((a, b) => a.key.localeCompare(b.key)),
  })).filter((g) => g.items.length);
  const gap = groups.length > 1 ? 0.09 : 0;
  // A minimum share keeps small groups visible next to large ones.
  const weights = groups.map((g) => Math.max(g.items.length, memories.length * 0.05));
  const total = weights.reduce((a, b) => a + b, 0);
  let angle = gap / 2;
  const nodes = new Map();
  const arcs = groups.map((g, i) => {
    const span = (Math.PI * 2 - gap * groups.length) * (weights[i] / total);
    g.items.forEach((m, n) => {
      const a = angle + span * ((n + 0.5) / g.items.length);
      nodes.set(m.memory_id, { memory: m, angle: a, point: at(RIM, a) });
    });
    const out = { kind: g.kind, count: g.items.length, d: arc(BAND, angle, angle + span) };
    angle += span + gap;
    return out;
  });
  return { arcs, nodes };
}

/**
 * The memory ring. `lit` maps memory ids to a 0..1 strength; when given, everything else recedes.
 * The list beside it carries the same content for keyboard and screen-reader users.
 */
export function Ring({ memories, links = [], lit = null, selected = null, onSelect, caption, compact = false }) {
  const [hover, setHover] = useState(null);
  const { arcs, nodes } = useMemo(() => layout(memories), [memories]);
  const focus = hover || selected;
  const near = useMemo(() => new Set(links.flatMap((l) => (l.source === focus ? [l.target] : l.target === focus ? [l.source] : []))), [links, focus]);
  const focused = focus && nodes.get(focus)?.memory;
  const litNodes = lit ? [...lit.keys()].map((id) => nodes.get(id)).filter(Boolean) : [];
  const size = memories.length > 90 ? 4 : memories.length > 40 ? 5.5 : 7;

  const chord = (a, b) => `M${xy(a.point)}Q${C} ${C} ${xy(b.point)}`;
  const dim = (id) => (focus ? id !== focus && !near.has(id) : lit ? !lit.has(id) : false);

  return html`<div class=${cx("ring", compact && "ring-compact")}>
    <svg viewBox="0 0 ${SIZE} ${SIZE}" role="img" aria-label="Memory ring: ${plural(memories.length, "memory", "memories")}${litNodes.length ? `, ${litNodes.length} recalled` : ""}">
      ${!memories.length && html`<path class="ring-empty" d=${arc(BAND, 0, Math.PI * 2)} />`}
      ${arcs.map((a) => html`<path key=${a.kind} class="ring-arc" d=${a.d} style=${{ stroke: kindColor(a.kind) }} />`)}
      <g class="ring-links">
        ${links.map((l) => {
          const a = nodes.get(l.source), b = nodes.get(l.target);
          if (!a || !b) return null;
          const on = focus && (l.source === focus || l.target === focus);
          return html`<path key=${l.source + l.target} class=${cx("ring-link", on && "is-on", (focus || lit) && !on && "is-dim")}
            d=${chord(a, b)} stroke-width=${(1 + (l.similarity - 0.35) * 4).toFixed(1)} />`;
        })}
        ${!focus && litNodes.length > 1 && litNodes.map((a, i) => {
          const b = litNodes[(i + 1) % litNodes.length];
          return litNodes.length === 2 && i ? null
            : html`<path key=${`lit${i}`} class="ring-link is-lit" d=${chord(a, b)} />`;
        })}
      </g>
      ${[...nodes.values()].map(({ memory: m, point: [x, y] }) => {
        const strength = lit?.get(m.memory_id);
        const r = m.memory_id === focus ? size + 3 : strength != null ? size + 1 + strength * 5 : size;
        return html`<g key=${m.memory_id} class=${cx("ring-node", dim(m.memory_id) && "is-dim")}
            onMouseEnter=${() => setHover(m.memory_id)} onMouseLeave=${() => setHover(null)}
            onClick=${() => onSelect?.(m.memory_id)}>
          <circle class="ring-hit" cx=${x} cy=${y} r=${Math.max(14, r)} />
          <circle class="ring-dot" cx=${x} cy=${y} r=${r} style=${{ fill: kindColor(m.kind) }} />
        </g>`;
      })}
    </svg>
    <div class="ring-center">
      ${focused ? html`<strong>${readable(focused.value)}</strong><span>${kindOf(focused.kind).one}</span>`
        : caption || html`<b>${memories.length}</b><span>${memories.length === 1 ? "memory" : "memories"}</span>`}
    </div>
  </div>`;
}
