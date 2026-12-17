import { createContext, useContext } from "react";

/** Web session from "Mit Claude anmelden" (one-time code from the MCP tool web_login). */
export type WebSession = {
  token: string;
  expires_at: string;
  user_id: string;
  email: string | null;
  client_name: string | null;
};

const KEY = "philoWebSession";
const CLIENT_KEY = "philoClientName";
const RETURN_KEY = "philoReturnPath";

type Listener = (s: WebSession | null) => void;
const listeners = new Set<Listener>();

export function loadSession(): WebSession | null {
  try {
    const s = JSON.parse(localStorage.getItem(KEY) || "null") as WebSession | null;
    if (!s?.token || new Date(s.expires_at).getTime() <= Date.now()) return null;
    return s;
  } catch {
    return null;
  }
}

export function saveSession(s: WebSession | null) {
  if (s) {
    localStorage.setItem(KEY, JSON.stringify(s));
    if (s.client_name) localStorage.setItem(CLIENT_KEY, s.client_name);
  } else {
    localStorage.removeItem(KEY);
  }
  listeners.forEach((l) => l(s));
}

export function onSessionChange(l: Listener) {
  listeners.add(l);
  return () => { listeners.delete(l); };
}

export const accessToken = async () => loadSession()?.token ?? null;

/** Name of the MCP client the user signed in with last ("Claude" if unknown). */
export const clientName = () => localStorage.getItem(CLIENT_KEY) || "Claude";

export const rememberReturnPath = (path: string) => localStorage.setItem(RETURN_KEY, path);
export function takeReturnPath(): string | null {
  const p = localStorage.getItem(RETURN_KEY);
  localStorage.removeItem(RETURN_KEY);
  return p;
}

export type AuthState = { session: WebSession | null; ready: boolean };
export const AuthContext = createContext<AuthState>({ session: null, ready: false });
export const useAuth = () => useContext(AuthContext);
