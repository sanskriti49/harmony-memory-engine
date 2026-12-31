import { html, useEffect, useLayoutEffect, useRef, useState, Icon, cx } from "./lib.js";
import { RingArcs, SEGMENTS, Wordmark } from "./logo.js";
import { reduced } from "./motion.js";
import { Button, IconButton } from "./ui.js";

const STEPS = [
  { title: "Say it once.", said: "I love filter coffee, and I can’t stand early meetings.",
    text: "Talk the way you normally would. Harmony picks out what’s worth keeping and gives each thing a point on the ring." },
  { title: "It comes back when it counts.", said: "Plan my Saturday with Ana.",
    text: "Ask for something later and the right memories light up. Every reply shows you which ones it used." },
  { title: "Change your mind.", said: "I moved to Porto last week.",
    text: "Life moves on, and so does the ring. New facts replace old ones instead of piling up beside them." },
  { title: "Forgotten means forgotten.", said: "Forget where I live.",
    text: "Erase one memory or every one. The chat it came from is cleared too, so it can’t find its way back." },
];
const PROMPTS = ["Plan my day", "What do you remember about me?", "Remind me to water the plants every Saturday", "I just started learning the cello", "What’s 18.5% of 2,450?"];

const RIM = 81, COUNTS = [5, 4, 1, 2, 2, 1, 3];
const NODES = (() => {
  let at = 0;
  return SEGMENTS.flatMap(([slot, share], s) => {
    const start = at;
    at += share;
    return Array.from({ length: COUNTS[s] }, (_, n) => {
      const angle = ((start + (share - 2.6) * ((n + 0.5) / COUNTS[s])) / 100) * Math.PI * 2;
      return { id: `${slot}-${n}`, x: RIM * Math.sin(angle), y: -RIM * Math.cos(angle) };
    });
  });
})();
const COFFEE = "2-1", MORNINGS = "2-2", HOME = "1-2", ANA = "7-1";
const LIT = [[], [COFFEE, MORNINGS], [COFFEE, MORNINGS, ANA], [HOME], [], []];
const point = (id) => NODES.find((n) => n.id === id);
const CHORDS = [[COFFEE, ANA], [ANA, MORNINGS]].map(([a, b]) => { const p = point(a), q = point(b); return `M${p.x} ${p.y}Q0 0 ${q.x} ${q.y}`; });
const TURN = -16;

const mix = (a, b, t) => a + (b - a) * t;
const ease = (t) => t * t * (3 - 2 * t);
let drawn = false;

function Middle({ step }) {
  return html`<div class="stage-middle" aria-hidden="true">
    ${step === 1 && html`<p key="1"><span>Loves filter coffee</span><span>Dislikes early meetings</span></p>`}
    ${step === 2 && html`<p key="2" class="is-low"><b>3</b><span>memories used</span></p>`}
    ${step === 3 && html`<p key="3"><s>Lives in Lisbon</s><strong>Lives in Porto</strong></p>`}
    ${step >= 4 && html`<p key="4"><strong>Gone</strong></p>`}
  </div>`;
}

export function HomeView({ app }) {
  const [step, setStep] = useState(0), [draft, setDraft] = useState("");
  const [draw] = useState(() => !drawn && !reduced());
  const page = useRef(), stage = useRef(), target = useRef(), ring = useRef(), slot = useRef(), arcs = useRef([]), letters = useRef([]), marks = useRef([]), foot = useRef();
  const wave = useRef({ x: null, lift: Array(7).fill(0), speed: Array(7).fill(0), frame: 0 });

  /** The ring is the wordmark's "o" at the top of the page, and grows into the stage as you scroll. */
  const place = () => {
    const el = page.current;
    if (!el) return;
    const height = el.clientHeight, along = Math.min(1, el.scrollTop / (height * 0.75));
    const t = reduced() ? Math.round(along) : ease(along);
    const base = stage.current.getBoundingClientRect(), from = slot.current.getBoundingClientRect(), to = target.current.getBoundingClientRect();
    const size = mix(from.width, to.width, t);
    const x = mix(from.left + from.width / 2, to.left + to.width / 2, t) - base.left, y = mix(from.top + from.height / 2, to.top + to.height / 2, t) - base.top;
    ring.current.style.transform = `translate(${x - size / 2}px, ${y - size / 2}px) scale(${size / to.width})`;
    ring.current.style.setProperty("--grown", t);
    foot.current.style.opacity = 1 - Math.min(1, along * 2.6);
    const width = mix(50.7, 11, t);
    arcs.current.forEach((arc) => { arc.setAttribute("r", 100 - width / 2); arc.setAttribute("stroke-width", width); });
    stage.current.style.setProperty("--x", `${to.left + to.width / 2 - base.left}px`);
    stage.current.style.setProperty("--y", `${to.top + to.height / 2 - base.top}px`);
    let now = 0;
    marks.current.forEach((mark, i) => { if (mark && mark.offsetTop < el.scrollTop + height * (i === STEPS.length ? 0.6 : 0.4)) now = i + 1; });
    setStep(now);
  };
  useLayoutEffect(() => {
    place();
    drawn = true;
    const watch = new ResizeObserver(place);
    // Late text or fonts can move the wordmark, so its surroundings are watched too.
    [page.current, foot.current].forEach((el) => watch.observe(el));
    return () => { watch.disconnect(); cancelAnimationFrame(wave.current.frame); };
  }, []);

  /** Letters ripple like plucked strings as the pointer crosses them. */
  const ripple = () => {
    const w = wave.current;
    let moving = false;
    letters.current.forEach((el, i) => {
      if (!el) return;
      const box = el.getBoundingClientRect(), near = w.x === null ? 0 : Math.exp(-(((w.x - box.left - box.width / 2) / (box.width * 0.9 || 1)) ** 2));
      w.speed[i] = (w.speed[i] + (-26 * near - w.lift[i]) * 0.09) * 0.84;
      w.lift[i] += w.speed[i];
      if (Math.abs(w.speed[i]) > 0.02 || Math.abs(w.lift[i] + 26 * near) > 0.05) moving = true;
      el.setAttribute("transform", `translate(0 ${w.lift[i].toFixed(2)})`);
    });
    place();
    w.frame = moving ? requestAnimationFrame(ripple) : 0;
  };
  const pluck = (x) => { if (reduced()) return; wave.current.x = x; if (!wave.current.frame) wave.current.frame = requestAnimationFrame(ripple); };
  const start = () => app.go(app.prefs.start_view);
  const next = () => marks.current[0].scrollIntoView({ behavior: reduced() ? "auto" : "smooth" });
  const turn = Math.min(step, 4) * TURN, fall = (-turn * Math.PI) / 180;

  return html`<main class=${cx("home", step > 0 && step <= STEPS.length && "is-flooded", step > STEPS.length && "is-past")} ref=${page} onScroll=${place} tabindex="-1">
    <div class="home-bar"><${Button} kind="primary" class=${cx("bar-open", step === 0 && "is-away")} tabindex=${step === 0 ? -1 : undefined} onClick=${start}>Open Harmony<//>
      ${app.accounts && !app.account && html`<${Button} onClick=${() => app.openAccount("in")}>Sign in<//>`}<${IconButton} icon=${app.dark ? "sun" : "moon"} label=${app.dark ? "Light theme" : "Dark theme"} onClick=${app.flipTheme} /></div>
    <div class="story">
      <div class="stage" ref=${stage} aria-hidden="true">
        ${STEPS.map((s, i) => html`<div key=${i} class=${cx("flood", `flood-${i + 1}`, step > i && "is-on")}></div>`)}
        <div class="stage-target" ref=${target}><${Middle} step=${step} /></div>
        <svg class=${cx("home-ring", draw && "is-drawing")} ref=${ring} viewBox="-100 -100 200 200">
          <g class="ring-turn" style=${{ transform: `rotate(${turn}deg)` }}>
            <${RingArcs} r="74.6" width="50.7" refs=${arcs} />
            <g class="stage-marks">
              ${CHORDS.map((d, i) => html`<path key=${i} class=${cx("stage-chord", step === 2 && "is-on")} d=${d} pathLength="1" />`)}
              ${NODES.map((n) => {
                const waiting = (n.id === COFFEE || n.id === MORNINGS) && step < 1, gone = n.id === HOME && step >= 4;
                const shift = waiting ? [n.x * -1.2 - 60, n.y * -1.2] : gone ? [Math.sin(fall) * 150, Math.cos(fall) * 150] : [0, 0];
                return html`<circle key=${n.id} cx=${n.x} cy=${n.y} r="6" class=${cx("stage-node", LIT[step].includes(n.id) && "is-lit", (waiting || gone) && "is-out", gone && "is-gone")}
                  style=${{ "--dx": `${shift[0]}px`, "--dy": `${shift[1]}px` }} />`;
              })}
            </g>
          </g>
        </svg>
      </div>
      <section class=${cx("hero", draw && "is-drawing")}>
        <div class="hero-mark" onPointerMove=${(e) => pluck(e.clientX)} onPointerLeave=${() => pluck(null)}><${Wordmark} slot=${slot} letters=${letters} draw=${draw} /></div>
        <div class="hero-foot" ref=${foot}>
          <h1>The assistant that remembers you.</h1>
          <div class="hero-side"><p>Harmony learns as you talk and uses it in every later chat. You can see, change or erase all of it.</p>
            <div class="row wrap"><${Button} kind="primary" onClick=${start}>Open Harmony<//><${Button} icon="down" onClick=${next}>See how it works<//></div>
            ${app.guest && html`<small>Free to try. No sign-up needed.</small>`}</div>
        </div>
      </section>
      ${STEPS.map((s, i) => html`<section key=${i} class=${cx("step", step === i + 1 && "is-on")} ref=${(el) => { marks.current[i] = el; }}><div class="step-body">
        <h2>${s.title}</h2><p>${s.text}</p><blockquote>${s.said}</blockquote></div></section>`)}
    </div>
    <section class="try" ref=${(el) => { marks.current[STEPS.length] = el; }}>
      <h2>Pick one and see.</h2>
      <ul>${PROMPTS.map((text, i) => html`<li key=${text}><button type="button" class=${`flood-${(i % 4) + 1}`} onClick=${() => app.ask(text)}><span>${text}</span><${Icon} name="send" size=${28} /></button></li>`)}</ul>
      <form onSubmit=${(e) => { e.preventDefault(); if (draft.trim()) app.ask(draft.trim()); }}>
        <label for="first">Or tell it one thing about you</label>
        <div><input id="first" value=${draft} maxlength="2000" autocomplete="off" placeholder="I’m learning to bake bread" onInput=${(e) => setDraft(e.target.value)} />
          <${Button} kind="primary" type="submit" disabled=${!draft.trim()}>Start talking<//></div>
        ${app.guest && html`<small>Other visitors can’t see what you save, and it’s erased after a day away.${app.model?.generative ? " Messages go to an AI provider, so don’t enter anything private." : ""}</small>`}
        <p class="own-key">Have an API key? <a href="#settings/model">Use any model you like</a></p>
      </form>
    </section>
  </main>`;
}
