import { useEffect, useRef, useState } from "react";
import { Link, Navigate, useLocation, useNavigate, useSearchParams } from "react-router-dom";
import { api, ApiError } from "../lib/api";
import { clientName, rememberReturnPath, saveSession, takeReturnPath, useAuth } from "../lib/auth";
import { useToast } from "../lib/toast";
import { usePageClass, useTitle } from "../lib/usePageClass";
import CatalogHeader from "./CatalogHeader";

const safePath = (p: string | null | undefined) => (p && p.startsWith("/") && !p.startsWith("//") ? p : null);

/**
 * "Mit Claude anmelden": opens Claude with a prepared message. Philo answers with a
 * one-time link (MCP tool web_login) that brings the user back here, signed in.
 */
export function ClaudeLoginButton({ returnPath, compact = false }: { returnPath?: string; compact?: boolean }) {
  const location = useLocation();
  const toast = useToast();
  const client = clientName();
  const path = safePath(returnPath) || location.pathname + location.search + location.hash;
  const message = `Philo, melde mich im Web an (zurück zu ${path}).`;

  const copy = async () => {
    rememberReturnPath(path);
    await navigator.clipboard.writeText(message).catch(() => undefined);
    toast(`Text kopiert. In ${client} einfügen und senden, dann den Link anklicken.`);
  };
  const open = () => {
    rememberReturnPath(path);
    if (client !== "Claude") return void copy();
    window.open(`https://claude.ai/new?q=${encodeURIComponent(message)}`, "_blank", "noopener");
  };

  if (compact) {
    return <button className="link-button" onClick={open}>Mit {client} anmelden</button>;
  }
  return (
    <span className="claude-login">
      <button className="btn primary" onClick={open}>Mit {client} anmelden</button>
      {client === "Claude" && (
        <button className="link-button small" onClick={copy} title="Für die Claude-App: Text kopieren und dort einfügen">
          oder Text kopieren
        </button>
      )}
    </span>
  );
}

/** /anmelden: explains the way in; signed-in users go straight on. */
export default function LoginPage() {
  usePageClass("page-start");
  useTitle("Anmelden");
  const { session } = useAuth();
  const [params] = useSearchParams();
  const next = safePath(params.get("next")) || "/";
  if (session) return <Navigate to={next} replace />;
  const client = clientName();
  return (
    <>
      <CatalogHeader />
      <main className="catalog login-page">
        <h1>Anmelden</h1>
        <p className="catalog-lead">
          Kommentare und Protokoll gehören zu deinem Philo-Konto in {client}. Zum Anmelden öffnet sich {client} mit
          einer kurzen Nachricht an Philo. Sende sie ab; Philo antwortet mit einem Link, der dich angemeldet hierher
          zurückbringt. Die Anmeldung gilt 30 Tage in diesem Browser.
        </p>
        <ClaudeLoginButton returnPath={next} />
      </main>
    </>
  );
}

const pending = new Map<string, ReturnType<typeof api.loginExchange>>();

/** /anmelden/link?c=<code>&r=<path>: the link from Philo. */
export function LinkLoginPage() {
  usePageClass("page-start");
  useTitle("Anmelden");
  const [params] = useSearchParams();
  const navigate = useNavigate();
  const toast = useToast();
  const { session } = useAuth();
  const sessionRef = useRef(session);
  const [failed, setFailed] = useState<string | null>(null);
  const code = params.get("c") || "";
  const target = safePath(params.get("r"));

  useEffect(() => {
    if (!code) { setFailed("Der Link enthält keinen Anmeldecode."); return; }
    // StrictMode runs effects twice; a code works only once.
    if (!pending.has(code)) pending.set(code, api.loginExchange(code));
    let live = true;
    pending.get(code)!
      .then((res) => {
        if (!live) return;
        const { return_path, ...s } = res;
        saveSession(s);
        toast(s.email ? `Angemeldet als ${s.email}.` : "Angemeldet.");
        navigate(target || safePath(return_path) || takeReturnPath() || "/", { replace: true });
      })
      .catch((err) => {
        if (!live) return;
        if (sessionRef.current) {
          // Old link, but already signed in here: just go on.
          navigate(target || "/", { replace: true });
          return;
        }
        setFailed(err instanceof ApiError && err.status === 410
          ? "Der Anmeldelink ist abgelaufen oder wurde schon benutzt."
          : "Anmelden hat nicht geklappt.");
      });
    return () => { live = false; };
  }, [code, target, navigate, toast]);

  if (!failed) return <div className="loading">Melde an …</div>;
  return (
    <>
      <CatalogHeader />
      <main className="catalog login-page">
        <h1>Anmelden</h1>
        <p className="error">{failed}</p>
        <p>Hol dir einen neuen Link: Die Nachricht an Philo ist schon vorbereitet.</p>
        <ClaudeLoginButton returnPath={target || "/"} />
        <p><Link to={target || "/"}>Ohne Anmeldung weiterlesen</Link></p>
      </main>
    </>
  );
}
