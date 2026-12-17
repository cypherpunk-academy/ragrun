import { Link } from "react-router-dom";
import type { ReactNode } from "react";
import { useAuth, supabase } from "../lib/supabase";

export default function CatalogHeader({ children }: { children?: ReactNode }) {
  const { session } = useAuth();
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
            <span>{session.user.email}</span>
            <button onClick={() => supabase?.auth.signOut()}>Abmelden</button>
          </>
        ) : (
          <Link to="/anmelden" style={{ color: "var(--accent)" }}>Anmelden</Link>
        )}
      </div>
    </header>
  );
}
