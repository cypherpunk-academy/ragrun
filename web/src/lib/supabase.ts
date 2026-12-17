import { createClient, type Session } from "@supabase/supabase-js";
import { createContext, useContext } from "react";

const url = import.meta.env.VITE_SUPABASE_URL as string | undefined;
const anon = import.meta.env.VITE_SUPABASE_ANON_KEY as string | undefined;

export const supabase = url && anon
  ? createClient(url, anon, { auth: { persistSession: true, autoRefreshToken: true } })
  : null;

export type AuthState = { session: Session | null; ready: boolean };
export const AuthContext = createContext<AuthState>({ session: null, ready: false });
export const useAuth = () => useContext(AuthContext);

export async function accessToken(): Promise<string | null> {
  if (!supabase) return null;
  const { data } = await supabase.auth.getSession();
  return data.session?.access_token ?? null;
}
