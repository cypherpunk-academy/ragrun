// Account hint from links out of Claude (?a=…): first 10 hex chars of
// sha256("philo-account:" + user_id). Same formula as app/mcp_server/citation.py.
const KEY = "philoLinkAccount";

export async function accountHint(userId: string): Promise<string> {
  const data = new TextEncoder().encode(`philo-account:${userId.trim().toLowerCase()}`);
  const digest = await crypto.subtle.digest("SHA-256", data);
  return Array.from(new Uint8Array(digest)).map((b) => b.toString(16).padStart(2, "0")).join("").slice(0, 10);
}

/** Remember the hint of the last link from Claude for this browser tab. */
export function rememberLinkAccount(hint: string | null) {
  const clean = (hint || "").replace(/[^0-9a-f]/gi, "").slice(0, 16).toLowerCase();
  if (clean) sessionStorage.setItem(KEY, clean);
}
export const linkAccount = () => sessionStorage.getItem(KEY);
export const forgetLinkAccount = () => sessionStorage.removeItem(KEY);
