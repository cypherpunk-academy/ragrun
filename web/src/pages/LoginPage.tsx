import { useState, type FormEvent } from "react";
import { Navigate, useSearchParams } from "react-router-dom";
import { supabase, useAuth } from "../lib/supabase";
import { usePageClass, useTitle } from "../lib/usePageClass";
import CatalogHeader from "./CatalogHeader";

/** E-mail code sign-in, same Supabase project and flow as the connector consent page. */
export default function LoginPage() {
  usePageClass("page-start");
  const { session } = useAuth();
  useTitle("Anmelden");
  const [params] = useSearchParams();
  const next = params.get("next") || "/";
  const [email, setEmail] = useState("");
  const [code, setCode] = useState("");
  const [sent, setSent] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  if (session) return <Navigate to={next.startsWith("/") ? next : "/"} replace />;

  async function send(e?: FormEvent) {
    e?.preventDefault();
    if (!supabase) return setError("Anmeldung ist nicht eingerichtet (Supabase-URL fehlt).");
    setBusy(true); setError(null);
    const { error } = await supabase.auth.signInWithOtp({ email: email.trim(), options: { shouldCreateUser: true } });
    setBusy(false);
    if (error) setError(error.message); else setSent(true);
  }
  async function verify(e: FormEvent) {
    e.preventDefault();
    if (!supabase) return;
    setBusy(true); setError(null);
    const { error } = await supabase.auth.verifyOtp({ email: email.trim(), token: code.trim(), type: "email" });
    setBusy(false);
    if (error) setError(error.message);
  }

  return (
    <>
      <CatalogHeader />
      <main className="catalog">
        <h1>Anmelden</h1>
        <p className="catalog-lead">
          Lesen geht ohne Anmeldung. Für Kommentare, Protokoll und die Übergabe an Philo brauchst du dasselbe
          Konto wie beim Philo-Connector in Claude.
        </p>
        <form className="login" onSubmit={sent ? verify : send}>
          <input type="email" required placeholder="E-Mail" value={email} autoComplete="email"
                 onChange={(e) => setEmail(e.target.value)} disabled={sent} />
          {sent && (
            <>
              <p className="hint">Wir haben dir einen Code geschickt.</p>
              <input inputMode="numeric" autoComplete="one-time-code" placeholder="Code" value={code}
                     onChange={(e) => setCode(e.target.value)} autoFocus />
            </>
          )}
          {error && <p className="error">{error}</p>}
          <div className="row">
            <button className="btn primary" type="submit" disabled={busy}>{sent ? "Anmelden" : "Code schicken"}</button>
            {sent && <button className="btn" type="button" disabled={busy} onClick={() => send()}>Neuer Code</button>}
          </div>
        </form>
      </main>
    </>
  );
}
