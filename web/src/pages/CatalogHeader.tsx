import { Link } from "react-router-dom";
import type { ReactNode } from "react";
import { saveSession, useAuth } from "../lib/auth";
import { api } from "../lib/api";
import { useEmbeddedHost } from "../lib/host";
import { ClaudeLoginButton } from "./ClaudeLogin";

export default function CatalogHeader({ children }: { children?: ReactNode }) {
  const { session } = useAuth();
  const embedded = useEmbeddedHost();
  if (embedded) {
    return (
      <header className="book-header catalog-header">
        <div className="book-header-text">
          <p className="book-header-line">
            <button type="button" className="home home-back" onClick={embedded.onBack}>‹ {embedded.backLabel}</button>
            {children}
          </p>
        </div>
      </header>
    );
  }
  return (
    <header className="book-header catalog-header">
      <div className="book-header-text">
        <p className="book-header-line">
          <Link className="home" to="/">Philo-Korpus</Link>
          {children}
        </p>
      </div>
      <div className="user-line">
        {session ? (
          <>
            <span>{session.email}</span>
            <button onClick={() => api.logout().catch(() => undefined).finally(() => saveSession(null))}>Abmelden</button>
          </>
        ) : (
          <ClaudeLoginButton compact />
        )}
      </div>
    </header>
  );
}
