import { html, useEffect, useLayoutEffect, useRef, useState, Icon, cx, kindColor, kindOf } from "./lib.js";

export const Button = ({ kind = "quiet", icon, children, class: extra, ...rest }) =>
  html`<button type="button" class=${cx("btn", `btn-${kind}`, extra)} ...${rest}>${icon && html`<${Icon} name=${icon} size=${18} />`}${children}</button>`;

export const IconButton = ({ icon, label, class: extra, ...rest }) =>
  html`<button type="button" class=${cx("icon-btn", extra)} aria-label=${label} title=${label} ...${rest}><${Icon} name=${icon} /></button>`;

export const Dot = ({ kind }) => html`<span class="dot" style=${{ background: kindColor(kind) }} title=${kindOf(kind).one}></span>`;

/** A button that opens a small list of actions. The native popover gives light dismiss and the top layer. */
export function Menu({ label, icon, items, above, class: extra, children }) {
  const [open, setOpen] = useState(false);
  const trigger = useRef(), menu = useRef();
  // Placed after the items have rendered, so the menu's real size is known.
  useLayoutEffect(() => {
    if (!open) return;
    const at = trigger.current.getBoundingClientRect(), box = menu.current.getBoundingClientRect(), gap = 6, zoom = menu.current.currentCSSZoom || 1;
    const top = above || at.bottom + gap + box.height > innerHeight ? at.top - box.height - gap : at.bottom + gap;
    menu.current.style.top = `${Math.max(gap, top) / zoom}px`;
    menu.current.style.left = `${Math.max(gap, Math.min(at.left, innerWidth - box.width - gap)) / zoom}px`;
    menu.current.querySelector("button")?.focus();
  }, [open]);
  const key = (e) => {
    const step = { ArrowDown: 1, ArrowUp: -1 }[e.key];
    if (!step) return;
    e.preventDefault();
    const all = [...menu.current.querySelectorAll("button")];
    all[(all.indexOf(document.activeElement) + step + all.length) % all.length].focus();
  };
  return html`<button type="button" ref=${trigger} class=${cx(icon && "icon-btn", extra, open && "is-open")} aria-label=${label} title=${label} aria-haspopup="menu" aria-expanded=${open} onClick=${() => menu.current.togglePopover()}>${children || html`<${Icon} name=${icon} size=${18} />`}</button>
    <div ref=${menu} popover="auto" role="menu" class="menu" onToggle=${(e) => setOpen(e.newState === "open")} onKeyDown=${key}>${open && items.map((i) => html`<button type="button" role="menuitem" key=${i.label} class=${cx(i.danger && "is-danger")} onClick=${() => { menu.current.hidePopover(); i.run(); }}><${Icon} name=${i.icon} size=${18} />${i.label}</button>`)}</div>`;
}

/** Native dialog: focus trapping, Escape and inert background come from the browser. */
export function Dialog({ title, onClose, children, wide }) {
  const ref = useRef();
  useEffect(() => { ref.current.showModal(); }, []);
  return html`<dialog ref=${ref} class=${cx("dialog", wide && "dialog-wide")} aria-label=${title}
      onClose=${onClose} onClick=${(ev) => ev.target === ref.current && ref.current.close()}>
    <div class="dialog-body">
      <header><h2>${title}</h2><${IconButton} icon="close" label="Close" onClick=${() => ref.current.close()} /></header>
      ${children}
    </div>
  </dialog>`;
}

export function Confirm({ title, body, action, onConfirm, onClose }) {
  const [busy, setBusy] = useState(false);
  const go = async () => { setBusy(true); try { await onConfirm(); } finally { onClose(); } };
  return html`<${Dialog} title=${title} onClose=${onClose}>
    <p>${body}</p>
    <footer class="row end"><${Button} onClick=${onClose}>Cancel<//><${Button} kind="danger" disabled=${busy} onClick=${go}>${action}<//></footer>
  <//>`;
}

export function Empty({ title, children }) {
  return html`<div class="empty"><h3>${title}</h3><p>${children}</p></div>`;
}
