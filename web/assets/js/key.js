/** Someone's own API key, kept in this tab, or on this device if they ask. The server only ever holds it in memory. */
const NAME = "harmony.key";
const read = (box) => { try { return JSON.parse(box().getItem(NAME)); } catch { return null; } };
const drop = (box) => { try { box().removeItem(NAME); } catch { /* storage unavailable */ } };
const tab = () => sessionStorage, device = () => localStorage;

export const savedKey = () => read(tab) || read(device);
export const isRemembered = () => !!read(device);
export function keepKey(details, remember) {
  forgetKey();
  try { (remember ? device() : tab()).setItem(NAME, JSON.stringify(details)); } catch { /* it still works until the page closes */ }
}
export function forgetKey() { drop(tab); drop(device); }

/** A message that is nothing but a key was almost certainly meant for Settings. */
export const looksLikeKey = (text) => /^(?:sk-[\w-]{20,}|gsk_\w{20,}|AIza[\w-]{20,}|AQ\.[\w.-]{20,}|xai-\w{20,}|csk-\w{20,})$/.test(text.trim());
