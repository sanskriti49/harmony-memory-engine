import { html, cx } from "./lib.js";

/** The share of the ring each kind takes in the logo, out of 100. */
export const SEGMENTS = [["1", 24], ["2", 20], ["3", 8], ["4", 12], ["5", 12], ["6", 8], ["7", 16]];
const LETTERS = {
  h: ["M20 20V200M20 146a46 46 0 0 1 92 0V200"],
  a: ["M250 200V150a48 48 0 1 0-96 0 48 48 0 1 0 96 0"],
  r: ["M296 200V146a46 46 0 0 1 46-46h12"],
  m: ["M396 200V142a42 42 0 0 1 84 0V200M480 142a42 42 0 0 1 84 0V200"],
  o: [],
  n: ["M760 200V146a46 46 0 0 1 92 0V200"],
  y: ["M896 100V154a46 46 0 0 0 92 0V100"],
};
const TAIL = "M988 100V240c0 46-34 64-88 60C756 289 690 254 540 254S330 320 160 288";
const HOOK = "M988 100V226a46 46 0 0 1-46 46h-34";
const O = { x: 662, y: 150, r: 50 };

export function RingArcs({ r, width, gap = 2.6, refs }) {
  let at = 0;
  return html`<g transform="rotate(-90)">${SEGMENTS.map(([slot, share], i) => {
    const start = at;
    at += share;
    return html`<circle key=${slot} class="logo-arc" ref=${refs && ((el) => { refs.current[i] = el; })} r=${r} stroke-width=${width} pathLength="100"
      stroke-dasharray=${`${share - gap} 100`} stroke-dashoffset=${-start} style=${{ "--c": `var(--kind-${slot})` }} />`;
  })}</g>`;
}

/**
 * The drawn wordmark: two lines moving together, with the memory ring as its "o".
 * `small` is the solid cut for the sidebar. `slot` leaves the "o" empty and hands back its place.
 */
export function Wordmark({ small = false, slot = null, letters = null, draw = false, label = "Harmony" }) {
  const line = small ? 27 : 34;
  return html`<svg class=${cx("wordmark", draw && "is-drawing")} viewBox="0 16 1008 306" role="img" aria-label=${label}>
    ${Object.entries(LETTERS).map(([name, paths], i) => {
      const all = name === "y" ? [...paths, small ? HOOK : TAIL] : paths;
      return html`<g key=${name} class="letter" style=${{ "--i": i }} ref=${letters && ((el) => { letters.current[i] = el; })}>
        ${all.map((d) => html`<path class="line" d=${d} pathLength="1" stroke-width=${line} />`)}
        ${!small && all.map((d) => html`<path class="line line-gap" d=${d} pathLength="1" stroke-width="12" />`)}
        ${name === "o" && (slot ? html`<circle ref=${slot} cx=${O.x} cy=${O.y} r=${O.r + line / 2} fill="none" />`
          : html`<g transform=${`translate(${O.x} ${O.y})`}><${RingArcs} r=${O.r} width=${line} /></g>`)}
      </g>`;
    })}
  </svg>`;
}

/** The wordmark, or the assistant's own name once someone has renamed it. */
export const Brand = ({ name }) => (name === "Harmony" ? html`<${Wordmark} small />`
  : html`<img src="/assets/icon.svg" width="28" height="28" alt="" /><span>${name}</span>`);
