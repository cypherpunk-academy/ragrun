// Philo reader as an MCP App: inline card with the paragraph, fullscreen with the whole text.
import "../../../app/reader/assets/book.css";
import "../styles/reader.css";
import "./mcp-app.css";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import { citationOf, readHref } from "../lib/format";
import type { NavEntry, Paragraph } from "../lib/types";
import { app, fetchChapter, webLoginUrl, type HostContext, type OpenResult, type ReaderChapter } from "./bridge";
import FullReader, { type Discuss } from "./FullReader";

const plain = (html: string) =>
  html.replace(/<[^>]+>/g, "").replace(/­/g, "").replace(/&nbsp;/g, " ").replace(/&amp;/g, "&").replace(/\s+/g, " ").trim();

/** zitierform for a paragraph (or range): the server's form for the opened chapter, else built locally. */
function zitierformOf(ch: ReaderChapter | null, open: OpenResult | null, n: number | null, to?: number | null): string {
  const abs = n == null ? null : to != null && to > n ? `${n}–${to}` : `${n}`;
  const sameChapter = ch && open && open.source_id === ch.source_id && open.segment_index === ch.segment_index;
  if (sameChapter && open.zitierform) {
    return abs == null ? open.zitierform.replace(/, Abs\. \d+$/, "") : open.zitierform.replace(/Abs\. \d+$/, `Abs. ${abs}`);
  }
  if (ch) return abs == null ? citationOf(ch) : `${citationOf(ch)}, Abs. ${abs}`;
  return open?.zitierform ?? "";
}

/** Text for sendMessage: one line of request, the marked text quoted (kept short). */
function discussText(d: Discuss, ch: ReaderChapter | null, open: OpenResult | null): string | null {
  if ("comment" in d) {
    const c = d.comment;
    const where = zitierformOf(ch, open, c.from_paragraph_number, c.to_paragraph_number);
    return `Philo, lass uns meinen Kommentar „${c.title ?? "Ohne Titel"}“ zu ${where} bearbeiten (comment_id ${c.id}).`;
  }
  const pid = ch?.paragraphs.find((p) => p.number === d.n)?.id ?? open?.paragraph_id;
  if (!pid) return null;
  let text = `Philo, lass uns über diese Stelle sprechen: ${zitierformOf(ch, open, d.n, d.to)} (paragraph_id ${pid}).`;
  const marked = (d.marked ?? "").replace(/[\u00ad\u200b]/g, "").replace(/\s+/g, " ").trim();
  if (marked) text += `\n\nMarkiert: „${marked.length > 1500 ? marked.slice(0, 1500) + " …" : marked}“`;
  return text;
}

function Reader() {
  const [host, setHost] = useState<HostContext | undefined>();
  const [open, setOpen] = useState<OpenResult | null>(null);
  const [targetId, setTargetId] = useState<string | null>(null);
  const [chapter, setChapter] = useState<ReaderChapter | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [busy, setBusy] = useState<"browser" | "philo" | null>(null);
  const [jump, setJump] = useState<{ id: string; seq: number } | null>(null);
  const clipRef = useRef<HTMLDivElement>(null);
  const state = useRef({ chapter, targetId, open });
  state.current = { chapter, targetId, open };

  // ---- loading ---------------------------------------------------------
  const loadChapter = useCallback(
    // focusId null: no paragraph marked (paging); the text starts at the top.
    async (args: { paragraph_id: string } | { source_id: string; segment: string }, focusId?: string | null) => {
      setError(null);
      try {
        const ch = await fetchChapter(args);
        const id = focusId === undefined ? ("paragraph_id" in args ? args.paragraph_id : null) : focusId;
        setChapter(ch);
        setTargetId(id);
        if (id) setJump((j) => ({ id, seq: (j?.seq ?? 0) + 1 }));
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
      if (ch?.paragraphs.some((p) => p.id === pid)) {
        setTargetId(pid);
        setJump((j) => ({ id: pid, seq: (j?.seq ?? 0) + 1 }));
        return ch;
      }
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
      // A sources card stays small: the chapter loads when the reader opens.
      if (sc.refs?.length) setTargetId(sc.paragraph_id);
      else void goTo(sc.paragraph_id);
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

  // Notices are short-lived, like the web reader's toasts.
  useEffect(() => {
    if (!notice) return;
    const t = setTimeout(() => setNotice(null), 4000);
    return () => clearTimeout(t);
  }, [notice]);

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

  // Fullscreen without text yet (a sources card was tapped): load the target's chapter.
  useEffect(() => {
    if (mode === "fullscreen" && open && !chapter && !error) void goTo(state.current.targetId ?? open.paragraph_id);
  }, [mode, open, chapter, error, goTo]);

  // ---- derived ----------------------------------------------------------
  const paragraphs: Paragraph[] = useMemo(() => chapter?.paragraphs ?? [], [chapter]);
  const target = paragraphs.find((p) => p.id === targetId) ?? null;
  const isLecture = (chapter?.source_type ?? "lecture") === "lecture";
  const wholeLabel = isLecture ? "Ganzen Vortrag lesen" : "Ganzes Kapitel lesen";
  const zitierform = zitierformOf(chapter, open, target?.number ?? open?.paragraph_number ?? null);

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

  async function discuss(d: Discuss = { n: target?.number ?? open?.paragraph_number ?? null }) {
    const text = discussText(d, chapter, open);
    if (!text) return;
    setBusy("philo"); setNotice(null);
    try {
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
    await loadChapter({ source_id: nav.source_id, segment: String(nav.segment_index) }, null);
  }

  // ---- views ------------------------------------------------------------
  const philoBtn = (
    <button type="button" className="mr-btn" disabled={busy === "philo" || !(targetId ?? open)} onClick={() => discuss()}>
      Mit Philo besprechen
    </button>
  );

  const refs = open?.refs ?? [];

  // What the reader shows goes to the model with the user's next message (not into the chat):
  // the open chapter, and the marked paragraph with its text. Unmarking leaves only the chapter.
  const sentContext = useRef("");
  useEffect(() => {
    if (!chapter || !app.getHostCapabilities()?.updateModelContext) return;
    const t = setTimeout(() => {
      const p = target;
      const lines = [
        "Philo-Leser in diesem Gespräch (vom Nutzer gerade angezeigt):",
        `Offen: ${zitierformOf(chapter, open, null)} (source_id ${chapter.source_id}, segment ${chapter.segment_index})`,
      ];
      if (p) {
        const text = plain(p.html);
        lines.push(
          `Markiert: ${zitierformOf(chapter, open, p.number)} (paragraph_id ${p.id})`,
          `Text: „${text.length > 2000 ? text.slice(0, 2000) + " …" : text}“`,
        );
      } else {
        lines.push("Kein Absatz markiert.");
      }
      const body = lines.join("\n");
      if (body === sentContext.current) return;
      sentContext.current = body;
      app.updateModelContext({
        content: [{ type: "text", text: body }],
        structuredContent: {
          source_id: chapter.source_id, segment_index: chapter.segment_index,
          paragraph_id: p?.id ?? null, paragraph_number: p?.number ?? null,
        },
      }).catch(() => { sentContext.current = ""; });
    }, 400);
    return () => clearTimeout(t);
  }, [chapter, target, open]);

  if (mode === "inline" && refs.length > 0) {
    return (
      <div className="mr mr-inline mr-sources">
        <div className="mr-sources-row">
          <span className="mr-sources-count" title={refs.map((r) => `[${r.n}] ${r.zitierform}`).join("\n")}>
            {refs.length === 1 ? "1 Beleg" : `${refs.length} Belege`}
          </span>
          <button type="button" className="mr-btn mr-sources-open" disabled={busy === "browser"} onClick={readWhole}>
            Im Leser öffnen ›
          </button>
        </div>
        {notice && <p className="mr-notice" role="status">{notice}</p>}
      </div>
    );
  }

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

  const fixedH = host?.containerDimensions && "height" in host.containerDimensions
    ? host.containerDimensions.height : undefined;
  return (
    <FullReader refs={refs} chapter={chapter} error={error} currentId={targetId} jump={jump} busy={busy} notice={notice}
                height={fixedH} citation={zitierformOf(chapter, open, null)}
                onSelect={setTargetId} onJump={(id) => void goTo(id)} onGoTo={(id) => void goTo(id)}
                onTurn={(nav) => void turn(nav)} onDiscuss={(d) => void discuss(d)}
                onBrowser={() => void openInBrowser()} onNotice={setNotice} />
  );
}

createRoot(document.getElementById("root")!).render(<Reader />);
