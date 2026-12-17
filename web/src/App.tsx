import { useEffect, useState } from "react";
import { BrowserRouter, Navigate, Route, Routes, useNavigate, useParams } from "react-router-dom";
import type { Session } from "@supabase/supabase-js";
import { AuthContext, supabase } from "./lib/supabase";
import { ToastProvider } from "./lib/toast";
import { api } from "./lib/api";
import { readHref } from "./lib/format";
import { rememberLinkAccount } from "./lib/account";
import StartPage from "./pages/StartPage";
import AuthorPage from "./pages/AuthorPage";
import SeriesPage from "./pages/SeriesPage";
import LoginPage from "./pages/LoginPage";
import ReaderPage from "./reader/ReaderPage";

/** /p/<paragraph_id>: find the chapter of a paragraph and open it there. */
function PassageRedirect() {
  const { paragraphId = "" } = useParams();
  const navigate = useNavigate();
  const hint = new URLSearchParams(window.location.search).get("a");
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    api.chapterOfParagraph(paragraphId)
      .then((ch) => {
        rememberLinkAccount(hint);
        navigate(readHref(ch.source_id, ch.segment_index, paragraphId), { replace: true });
      })
      .catch(() => setError("Dieser Absatz existiert nicht oder wurde entfernt."));
  }, [paragraphId, navigate, hint]);
  return <div className={error ? "error-box" : "loading"}>{error ?? "Lade …"}</div>;
}

export default function App() {
  const [auth, setAuth] = useState<{ session: Session | null; ready: boolean }>({ session: null, ready: !supabase });
  useEffect(() => {
    if (!supabase) return;
    supabase.auth.getSession().then(({ data }) => setAuth({ session: data.session, ready: true }));
    const { data } = supabase.auth.onAuthStateChange((_e, session) => setAuth({ session, ready: true }));
    return () => data.subscription.unsubscribe();
  }, []);

  return (
    <AuthContext.Provider value={auth}>
      <ToastProvider>
        <BrowserRouter>
          <Routes>
            <Route path="/" element={<StartPage />} />
            <Route path="/autor/:slug" element={<AuthorPage />} />
            <Route path="/reihe/:id" element={<SeriesPage />} />
            <Route path="/lesen/:sourceId/:segment?" element={<ReaderPage />} />
            <Route path="/p/:paragraphId" element={<PassageRedirect />} />
            <Route path="/passage/:paragraphId" element={<PassageRedirect />} />
            <Route path="/anmelden" element={<LoginPage />} />
            <Route path="*" element={<Navigate to="/" replace />} />
          </Routes>
        </BrowserRouter>
      </ToastProvider>
    </AuthContext.Provider>
  );
}
