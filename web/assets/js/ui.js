import { html, useEffect, useRef, useState, Icon, cx, kindColor, kindOf } from "./lib.js";

export const Button = ({ kind = "quiet", icon, children, class: extra, ...rest }) =>
  html`<button type="button" class=${cx("btn", `btn-${kind}`, extra)} ...${rest}>${icon && html`<${Icon} name=${icon} size=${18} />`}${children}</button>`;

export const IconButton = ({ icon, label, class: extra, ...rest }) =>
  html`<button type="button" class=${cx("icon-btn", extra)} aria-label=${label} title=${label} ...${rest}><${Icon} name=${icon} /></button>`;

export const Dot = ({ kind }) => html`<span class="dot" style=${{ background: kindColor(kind) }} title=${kindOf(kind).one}></span>`;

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
