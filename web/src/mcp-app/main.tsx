// Philo reader as an MCP App: inline card with the paragraph, fullscreen with the whole text.
import "../../../app/reader/assets/book.css";
import "../styles/reader.css";
import "./mcp-app.css";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import { citationOf, readHref } from "../lib/format";
import type { NavEntry, Paragraph } from "../lib/types";
import { app, fetchChapter, webLoginUrl, type HostContext, type OpenResult, type ReaderChapter } from "./bridge";

const plain = (html: string) =>
  html.replace(/<[^>]+>/g, "").replace(/­/g, "").replace(/&nbsp;/g, " ").replace(/&amp;/g, "&").replace(/\s+/g, " ").trim();

/** zitierform for a paragraph: the server's form when it is the opened chapter, else built locally. */
function zitierformOf(ch: ReaderChapter | null, open: OpenResult | null, n: number | null): string {
  const sameChapter = ch && open && open.source_id === ch.source_id && open.segment_index === ch.segment_index;
  if (sameChapter && open.zitierform) {
    return n == null ? open.zitierform.replace(/, Abs\. \d+$/, "") : open.zitierform.replace(/Abs\. \d+$/, `Abs. ${n}`);
  }
  if (ch) return n == null ? citationOf(ch) : `${citationOf(ch)}, Abs. ${n}`;
  return open?.zitierform ?? "";
}

function Reader() {
  const [host, setHost] = useState<HostContext | undefined>();
  const [open, setOpen] = useState<OpenResult | null>(null);
  const [targetId, setTargetId] = useState<string | null>(null);
  const [chapter, setChapter] = useState<ReaderChapter | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [busy, setBusy] = useState<"browser" | "philo" | null>(null);
  const scrollRef = useRef<HTMLDivElement>(null);
  const clipRef = useRef<HTMLDivElement>(null);
  const state = useRef({ chapter, targetId, open });
  state.current = { chapter, targetId, open };

  // ---- loading ---------------------------------------------------------
  const loadChapter = useCallback(
    async (args: { paragraph_id: string } | { source_id: string; segment: string }, focusId?: string) => {
      setError(null);
      try {
        const ch = await fetchChapter(args);
        setChapter(ch);
        setTargetId(focusId ?? ("paragraph_id" in args ? args.paragraph_id : ch.paragraphs[0]?.id ?? null));
        return ch;
      } catch (e) {
        setError(e instanceof Error ? e.message : String(e));
        return null;
      }
    },
    [],
  );

  /** Show a paragraph; loads its chapter when it is not the one on screen. */
  const goTo = useCallback(
    async (pid: string) => {
      const ch = state.current.chapter;
      if (ch?.paragraphs.some((p) => p.id === pid)) { setTargetId(pid); return ch; }
      return loadChapter({ paragraph_id: pid });
    },
    [loadChapter],
  );

  // ---- host bridge (handlers before connect) ---------------------------
  const connected = useRef(false);
  useEffect(() => {
    if (connected.current) return;
    connected.current = true;
    app.ontoolinput = ({ arguments: args }) => {
      const pid = typeof args?.paragraph_id === "string" ? args.paragraph_id : null;
      if (pid) setTargetId(pid);
    };
    app.ontoolresult = (res) => {
      const sc = res.structuredContent as OpenResult | undefined;
      if (res.isError || !sc?.paragraph_id) {
        const t = res.content?.find((c) => c.type === "text") as { text?: string } | undefined;
        setError(t?.text || "Der Absatz wurde nicht gefunden.");
        return;
      }
      setOpen(sc);
      void goTo(sc.paragraph_id);
    };
    app.onhostcontextchanged = (ctx) => setHost((h) => ({ ...h, ...ctx }));
    app.onlisttools = async () => ({
      tools: [{
        name: "go_to_paragraph",
        title: "Im Leser blättern",
        description: "Show a paragraph in the open Philo reader and highlight it. Pass paragraph_id (from search or get_passage), or paragraph_number in the chapter on screen.",
        inputSchema: {
          type: "object",
          properties: {
            paragraph_id: { type: "string", description: "Paragraph UUID; may be in another chapter or lecture." },
            paragraph_number: { type: "integer", description: "Paragraph number in the chapter on screen." },
          },
        },
      }],
    });
    app.oncalltool = async ({ name, arguments: args }) => {
      const fail = (text: string) => ({ content: [{ type: "text" as const, text }], isError: true });
      if (name !== "go_to_paragraph") return fail(`Unbekanntes Werkzeug: ${name}`);
      let pid = typeof args?.paragraph_id === "string" ? args.paragraph_id.trim() : "";
      const num = typeof args?.paragraph_number === "number" ? args.paragraph_number : null;
      const current = state.current.chapter;
      if (!pid && num != null) pid = current?.paragraphs.find((p) => p.number === num)?.id ?? "";
      if (!pid) return fail("Absatz nicht gefunden. paragraph_id oder eine Absatznummer des offenen Kapitels angeben.");
      const ch = await goTo(pid);
      const p = ch?.paragraphs.find((x) => x.id === pid);
      if (!ch || !p) return fail("Absatz nicht gefunden.");
      const zf = zitierformOf(ch, state.current.open, p.number);
      return { content: [{ type: "text" as const, text: `Der Leser zeigt jetzt ${zf}.\n\n${plain(p.html)}` }] };
    };
    app.connect().then(() => setHost(app.getHostContext())).catch((e) => setError(String(e)));
  }, [goTo]);

  // ---- host context → theme, safe areas ---------------------------------
  const mode = host?.displayMode === "fullscreen" ? "fullscreen" : "inline";
  const canFullscreen = host?.availableDisplayModes ? host.availableDisplayModes.includes("fullscreen") : false;
  useEffect(() => {
    document.documentElement.setAttribute("data-theme", host?.theme === "dark" ? "dark" : "default");
    document.documentElement.dataset.mode = mode;
    const s = host?.safeAreaInsets;
    const root = document.documentElement.style;
    root.setProperty("--safe-top", `${s?.top ?? 0}px`);
    root.setProperty("--safe-right", `${s?.right ?? 0}px`);
    root.setProperty("--safe-bottom", `${s?.bottom ?? 0}px`);
    root.setProperty("--safe-left", `${s?.left ?? 0}px`);
  }, [host, mode]);

  // ---- derived ----------------------------------------------------------
  const paragraphs: Paragraph[] = useMemo(() => chapter?.paragraphs ?? [], [chapter]);
  const target = paragraphs.find((p) => p.id === targetId) ?? null;
  const isLecture = (chapter?.source_type ?? "lecture") === "lecture";
  const wholeLabel = isLecture ? "Ganzen Vortrag lesen" : "Ganzes Kapitel lesen";
  const zitierform = zitierformOf(chapter, open, target?.number ?? open?.paragraph_number ?? null);

  // Fullscreen: bring the target paragraph into view whenever it or the chapter changes.
  useEffect(() => {
    if (mode !== "fullscreen" || !targetId) return;
    requestAnimationFrame(() => {
      const el = document.getElementById(targetId);
      if (!el) return;
      el.scrollIntoView({ block: "start" });
      el.classList.remove("is-flash"); void el.offsetWidth; el.classList.add("is-flash");
    });
  }, [mode, targetId, chapter]);

  // Inline: the clip has no scrolling of its own; start it at the target with two lines of lead-in.
  useEffect(() => {
    const clip = clipRef.current;
    const el = targetId ? document.getElementById(targetId) : null;
    if (mode !== "inline" || !clip || !el) return;
    const lead = parseFloat(getComputedStyle(el).lineHeight) * 2 || 48;
    clip.scrollTop = Math.max(0, el.offsetTop - lead); // clip is the offsetParent
    clip.classList.toggle("is-led", clip.scrollTop > 0);
  });

  // ---- actions (all from a click) ---------------------------------------
  function currentPath(): string {
    if (chapter) return readHref(chapter.source_id, chapter.segment_index, targetId ?? undefined);
    return open?.web_path ?? "/";
  }

  async function openInBrowser() {
    setBusy("browser"); setNotice(null);
    try {
      const path = currentPath();
      // Signed-in link first; the plain web reader link if sign-in is not possible.
      let url = await webLoginUrl(path).catch(() => null);
      if (!url) {
        const base = chapter?.web_url ?? open?.web_url ?? "";
        url = base ? base.replace(/\/lesen\/.*$/, "") + path : null;
      }
      if (!url) { setNotice("Der Web-Leser ist nicht erreichbar."); return; }
      const { isError } = await app.openLink({ url });
      if (isError) setNotice("Der Browser ließ sich nicht öffnen.");
    } catch {
      setNotice("Der Browser ließ sich nicht öffnen.");
    } finally {
      setBusy(null);
    }
  }

  async function readWhole() {
    if (canFullscreen) {
      // Must be the first await in the click handler (user activation).
      const { mode: got } = await app.requestDisplayMode({ mode: "fullscreen" });
      if (got === "fullscreen") return;
    }
    await openInBrowser();
  }

  async function discuss() {
    const n = target?.number ?? open?.paragraph_number ?? null;
    const pid = targetId ?? open?.paragraph_id;
    if (!pid) return;
    setBusy("philo"); setNotice(null);
    try {
      const text = `Philo, lass uns über diese Stelle sprechen: ${zitierformOf(chapter, open, n)} (paragraph_id ${pid}).`;
      const { isError } = await app.sendMessage({ role: "user", content: [{ type: "text", text }] });
      if (isError) setNotice("Die Nachricht wurde nicht übernommen.");
    } catch {
      // The host may still have the message; do not claim it was lost.
    } finally {
      setBusy(null);
    }
  }

  async function turn(nav: NavEntry) {
    if (!nav) return;
    setNotice(null);
    await loadChapter({ source_id: nav.source_id, segment: String(nav.segment_index) }, nav.first_paragraph_id);
    scrollRef.current?.scrollTo({ top: 0 });
  }

  // ---- views ------------------------------------------------------------
  const philoBtn = (
    <button type="button" className="mr-btn" disabled={busy === "philo" || !(targetId ?? open)} onClick={discuss}>
      Mit Philo besprechen
    </button>
  );

  if (mode === "inline") {
    const idx = target ? paragraphs.indexOf(target) : -1;
    const shown: Paragraph[] = idx >= 0
      ? paragraphs.slice(Math.max(0, idx - 1), idx + 2)
      : open ? [{ id: open.paragraph_id, number: open.paragraph_number ?? 0, html: open.text }] : [];
    const maxH = host?.containerDimensions && "maxHeight" in host.containerDimensions
      ? host.containerDimensions.maxHeight : undefined;
    return (
      <div className="mr mr-inline">
        <p className="mr-cite">{zitierform || "Philo-Leser"}</p>
        {error && <p className="mr-error">{error}</p>}
        {shown.length === 0 && !error && <div className="mr-skeleton" aria-label="Lädt" />}
        <div className="mr-clip" ref={clipRef} style={maxH ? { maxHeight: Math.max(120, maxH - 170) } : undefined}>
          {shown.map((p) => (
            <p key={p.id} id={p.id} className={"book-paragraph" + (p.id === (targetId ?? open?.paragraph_id) ? " is-current" : "")}>
              <span className="p-num">{p.number}|</span> <span dangerouslySetInnerHTML={{ __html: p.html }} />
            </p>
          ))}
        </div>
        <div className="mr-actions">
          <button type="button" className="mr-btn mr-primary" disabled={busy === "browser"} onClick={readWhole}>
            {wholeLabel}
          </button>
          {philoBtn}
        </div>
        {notice && <p className="mr-notice" role="status">{notice}</p>}
      </div>
    );
  }

  const title = chapter ? chapter.lecture?.title || chapter.segment_title || chapter.source_title : "";
  const meta = chapter
    ? isLecture
      ? [chapter.lecture?.place, chapter.lecture?.date_display].filter(Boolean).join(", ")
      : chapter.segment_title && chapter.source_title !== chapter.segment_title ? chapter.source_title : ""
    : "";
  const parts = chapter ? [...chapter.header.leading, ...chapter.header.tail] : [];
  const fixedH = host?.containerDimensions && "height" in host.containerDimensions
    ? host.containerDimensions.height : undefined;

  return (
    <div className="mr mr-full" style={fixedH ? { height: fixedH } : undefined}>
      <header className="mr-bar">
        <button type="button" className="mr-arrow" disabled={!chapter?.prev} onClick={() => turn(chapter?.prev ?? null)}
                title={chapter?.prev ? `Zurück: ${chapter.prev.title ?? ""}` : undefined} aria-label="Zurück">‹</button>
        <div className="mr-bar-text">
          <p className="book-header-line">
            {parts.map((part, i) => (
              <span key={i}>{i > 0 && <span className="book-header-sep">·</span>}<span className="book-header-keep">{part}</span></span>
            ))}
          </p>
          {chapter?.header.second_line && (
            <p className="book-header-secondary">
              <span className="book-header-secondary-prefix">{chapter.header.second_line.label}:</span>{" "}
              <span className="book-header-secondary-title">{chapter.header.second_line.title}</span>
            </p>
          )}
        </div>
        <button type="button" className="mr-arrow" disabled={!chapter?.next} onClick={() => turn(chapter?.next ?? null)}
                title={chapter?.next ? `Weiter: ${chapter.next.title ?? ""}` : undefined} aria-label="Weiter">›</button>
      </header>
      <div className="mr-scroll" ref={scrollRef}>
        {error && <p className="mr-error">{error}</p>}
        {!chapter && !error && <div className="mr-skeleton" aria-label="Lädt" />}
        {chapter && (
          <main className="book-card"
                onClick={(e) => {
                  const t = e.target as HTMLElement;
                  const ref = t.closest<HTMLAnchorElement>("a.page-ref");
                  if (ref) {
                    e.preventDefault();
                    const pid = ref.getAttribute("href")?.split("/").pop();
                    if (pid) void goTo(pid);
                    return;
                  }
                  const p = t.closest<HTMLElement>(".book-paragraph");
                  if (p && !t.closest("a, button") && !String(window.getSelection() ?? "")) setTargetId(p.id);
                }}>
            <h1>{title}</h1>
            {meta && <p className="book-meta">{meta}</p>}
            {paragraphs.map((p) => (
              <p key={p.id} id={p.id} className={"book-paragraph" + (p.id === targetId ? " is-current" : "")}>
                <span className="p-num">{p.number}|</span> <span dangerouslySetInnerHTML={{ __html: p.html }} />
              </p>
            ))}
          </main>
        )}
      </div>
      <footer className="mr-actions mr-dock">
        {philoBtn}
        <button type="button" className="mr-btn" disabled={busy === "browser"} onClick={openInBrowser}>
          Im Browser öffnen
        </button>
      </footer>
      {notice && <p className="mr-notice mr-toast" role="status">{notice}</p>}
    </div>
  );
}

createRoot(document.getElementById("root")!).render(<Reader />);
