// Same localStorage keys as the static corpus reader (reader.js).
const d = document.documentElement;

export type Theme = "default" | "dark";
export type Size = "base" | "l" | "xl";
export type PhiloClient = "claude" | "copy";

export const getTheme = (): Theme => (d.getAttribute("data-theme") as Theme) || "default";
export const getSize = (): Size => (d.getAttribute("data-size") as Size) || "base";
export const getClient = (): PhiloClient => (localStorage.getItem("philoClient") as PhiloClient) || "claude";

export function setTheme(t: Theme) {
  d.setAttribute("data-theme", t);
  try { localStorage.setItem("readerTheme", t); } catch { /* private mode */ }
}
export function setSize(s: Size) {
  if (s === "base") d.removeAttribute("data-size"); else d.setAttribute("data-size", s);
  try { localStorage.setItem("readerSize", s); } catch { /* private mode */ }
}
export function setClient(c: PhiloClient) {
  try { localStorage.setItem("philoClient", c); } catch { /* private mode */ }
}
