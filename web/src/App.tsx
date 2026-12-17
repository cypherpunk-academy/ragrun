import { useEffect, useState } from "react";
import { BrowserRouter, Navigate, Route, Routes, useNavigate, useParams } from "react-router-dom";
import { AuthContext, loadSession, onSessionChange, type AuthState } from "./lib/auth";
import { ToastProvider } from "./lib/toast";
import { api } from "./lib/api";
import { readHref } from "./lib/format";
import StartPage from "./pages/StartPage";
import AuthorPage from "./pages/AuthorPage";
import SeriesPage from "./pages/SeriesPage";
import LoginPage, { LinkLoginPage } from "./pages/ClaudeLogin";
import ReaderPage from "./reader/ReaderPage";

/** /p/<paragraph_id>: find the chapter of a paragraph and open it there. */
function PassageRedirect() {
  const { paragraphId = "" } = useParams();
  const navigate = useNavigate();
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    api.chapterOfParagraph(paragraphId)
      .then((ch) => navigate(readHref(ch.source_id, ch.segment_index, paragraphId), { replace: true }))
      .catch(() => setError("Dieser Absatz existiert nicht oder wurde entfernt."));
  }, [paragraphId, navigate]);
  return <div className={error ? "error-box" : "loading"}>{error ?? "Lade …"}</div>;
}

export default function App() {
  const [auth, setAuth] = useState<AuthState>(() => ({ session: loadSession(), ready: true }));
  useEffect(() => {
    const off = onSessionChange((session) => setAuth({ session, ready: true }));
    // Signed in or out in another tab.
    const onStorage = (e: StorageEvent) => { if (e.key === "philoWebSession") setAuth({ session: loadSession(), ready: true }); };
    window.addEventListener("storage", onStorage);
    return () => { off(); window.removeEventListener("storage", onStorage); };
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
            <Route path="/anmelden/link" element={<LinkLoginPage />} />
            <Route path="*" element={<Navigate to="/" replace />} />
          </Routes>
        </BrowserRouter>
      </ToastProvider>
    </AuthContext.Provider>
  );
}
