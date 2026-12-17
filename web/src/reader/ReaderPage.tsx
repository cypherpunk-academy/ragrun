import { useCallback, useEffect, useMemo, useRef, useState, type MouseEvent as RMouseEvent, type ReactNode } from "react";
import { useLocation, useNavigate, useParams } from "react-router-dom";
import { api, ApiError } from "../lib/api";
import { citationOf, firstWords, rangeLabel } from "../lib/format";
import { getClient } from "../lib/settings";
import { supabase, useAuth } from "../lib/supabase";
import { useAccountMismatch } from "../lib/useAccountMismatch";
import { useToast } from "../lib/toast";
import type { Chapter, Comment, ProtocolEntry } from "../lib/types";
import { usePageClass } from "../lib/usePageClass";
import ReaderHeader from "./ReaderHeader";
import { CardMenu, ContextMenu } from "./Menus";
import { CommentEditor, CommentList, ProtocolPanel, commentCovers, type Draft } from "./Sidebar";
import { Bubble, Pen, Plus } from "./icons";

type Sel = { text: string; n: number; to: number };
type Editing = { type: "comment"; draft: Draft; baseline: Draft } | { type: "protocol" } | null;
type MenuState = { x: number; y: number; sel: Sel | null } | null;
type CardMenuState = { x: number; y: number; comment: Comment; key: string } | null;

const WIDE = 1100;

function draftOf(c: Comment): Draft {
  return {
    id: c.id, version: c.version, title: c.title ?? "", content: c.content ?? "",
    from: c.from_paragraph_number, to: c.to_paragraph_number, anchorStatus: c.anchor_status,
  };
}
const sameDraft = (a: Draft, b: Draft) =>
  a.title.trim() === b.title.trim() && a.content === b.content && a.from === b.from && a.to === b.to;

export default function ReaderPage() {
  usePageClass("page-reader");
  const { sourceId = "", segment } = useParams();
  const location = useLocation();
  const navigate = useNavigate();
  const toast = useToast();
  const { session, ready } = useAuth();
  const { mismatch, dismiss: acceptAccount } = useAccountMismatch();
  // Wrong account for this link: behave as signed out for everything personal.
  const signedIn = !!session && !mismatch;

  const [chapter, setChapter] = useState<Chapter | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [comments, setComments] = useState<Comment[]>([]);
  const [protocol, setProtocol] = useState<ProtocolEntry[] | null>(null);
  const [currentN, setCurrentN] = useState<number | null>(null);
  const [viewN, setViewN] = useState(1);
  const [sidebarOpen, setSidebarOpen] = useState(() => window.innerWidth >= WIDE);
  const [tab, setTab] = useState<"list" | "edit">("list");
  const [editing, setEditing] = useState<Editing>(null);
  const [saving, setSaving] = useState(false);
  const [editError, setEditError] = useState<{ text: string; reload: boolean } | null>(null);
  const [renaming, setRenaming] = useState<string | null>(null);
  const [confirmDelete, setConfirmDelete] = useState<string | null>(null);
  const [menu, setMenu] = useState<MenuState>(null);
  const [cardMenu, setCardMenu] = useState<CardMenuState>(null);
  const [selBtn, setSelBtn] = useState<{ x: number; y: number } | null>(null);
  const mainRef = useRef<HTMLElement>(null);
  const renameStarted = useRef(0);
  const sidebarRef = useRef<HTMLElement>(null);

  const paragraphs = useMemo(() => chapter?.paragraphs ?? [], [chapter]);
  const idOf = useCallback((n: number | null) => paragraphs.find((p) => p.number === n)?.id ?? null, [paragraphs]);
  const isLecture = chapter?.source_type === "lecture";
  const wholeLabel = isLecture ? "Ganzer Vortrag" : "Ganzes Kapitel";
  const citation = chapter ? citationOf(chapter) : "";
  const loginHref = `/anmelden?next=${encodeURIComponent(location.pathname + location.hash)}`;

  // ---- loading ---------------------------------------------------------
  useEffect(() => {
    let live = true;
    setChapter(null); setLoadError(null); setEditing(null); setTab("list"); setProtocol(null); setCurrentN(null);
    api.chapter(sourceId, segment)
      .then((ch) => { if (live) { setChapter(ch); document.title = `${citationOf(ch)} · Philo`; } })
      .catch((e) => live && setLoadError(e instanceof ApiError && e.status === 404 ? "Dieser Text wurde nicht gefunden." : String(e)));
    return () => { live = false; };
  }, [sourceId, segment]);

  const reloadComments = useCallback(async () => {
    if (!chapter || !signedIn) { setComments([]); return [] as Comment[]; }
    const { comments } = await api.comments(chapter.source_id, chapter.segment_index);
    setComments(comments);
    return comments;
  }, [chapter, signedIn]);

  useEffect(() => { if (ready) reloadComments().catch((e) => toast(`Kommentare: ${e.message}`)); }, [ready, reloadComments, toast]);

  // Deep link: /lesen/…#<paragraph_id> marks and scrolls to that paragraph.
  useEffect(() => {
    if (!chapter || !location.hash) { window.scrollTo(0, 0); return; }
    const pid = decodeURIComponent(location.hash.slice(1));
    const p = paragraphs.find((x) => x.id === pid);
    if (!p) return;
    setCurrentN(p.number);
    requestAnimationFrame(() => scrollToN(p.number, "auto"));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [chapter]);

  // ---- layout: sidebar class on body, scroll tracking ---------------------
  useEffect(() => {
    document.body.classList.toggle("sidebar-open", sidebarOpen);
    return () => document.body.classList.remove("sidebar-open");
  }, [sidebarOpen]);

  const headerHeight = () => document.getElementById("header")?.offsetHeight ?? 60;
  const paraEl = (n: number) => mainRef.current?.querySelector<HTMLElement>(`[data-n="${n}"]`) ?? null;
  function scrollToN(n: number, behavior: ScrollBehavior = "smooth") {
    const el = paraEl(n);
    if (el) window.scrollTo({ top: el.getBoundingClientRect().top + window.scrollY - headerHeight() - 16, behavior });
  }

  useEffect(() => {
    const onScroll = () => {
      const top = headerHeight() + 8;
      let best = paragraphs[0]?.number ?? 1;
      for (const p of paragraphs) {
        const el = paraEl(p.number);
        if (el && el.getBoundingClientRect().bottom > top) { best = p.number; break; }
      }
      setViewN(best);
    };
    onScroll();
    window.addEventListener("scroll", onScroll, { passive: true });
    return () => window.removeEventListener("scroll", onScroll);
  }, [paragraphs]);

  // Wheel over the comment list scrolls the text (the list follows the text).
  useEffect(() => {
    const el = sidebarRef.current;
    if (!el) return;
    const onWheel = (e: WheelEvent) => {
      if (tab !== "list") return;
      e.preventDefault();
      const dy = e.deltaMode === 1 ? e.deltaY * 16 : e.deltaMode === 2 ? e.deltaY * window.innerHeight : e.deltaY;
      window.scrollBy(0, dy);
    };
    el.addEventListener("wheel", onWheel, { passive: false });
    return () => el.removeEventListener("wheel", onWheel);
  }, [tab]);

  // ---- selection -------------------------------------------------------
  const currentSelection = useCallback((): Sel | null => {
    const s = window.getSelection();
    const text = String(s ?? "").trim();
    if (!s || !text || !s.rangeCount) return null;
    const paraOf = (node: Node | null) => {
      const el = node && (node.nodeType === 1 ? (node as Element) : node.parentElement);
      const p = el?.closest<HTMLElement>(".book-paragraph");
      return p && mainRef.current?.contains(p) ? Number(p.dataset.n) : null;
    };
    let a = paraOf(s.anchorNode), f = paraOf(s.focusNode);
    if (a == null && f == null) return null;
    a ??= f; f ??= a;
    return { text, n: Math.min(a!, f!), to: Math.max(a!, f!) };
  }, []);

  useEffect(() => {
    const onSel = () => {
      const sel = currentSelection();
      if (!sel) { setSelBtn(null); return; }
      const r = window.getSelection()!.getRangeAt(0).getBoundingClientRect();
      setSelBtn({ x: Math.min(window.innerWidth - 120, r.right + 6), y: Math.max(headerHeight() + 6, r.top - 36) });
    };
    document.addEventListener("selectionchange", onSel);
    return () => document.removeEventListener("selectionchange", onSel);
  }, [currentSelection]);

  // ---- global close: click outside, Esc ----------------------------------
  useEffect(() => {
    const onClick = () => { setMenu(null); setCardMenu(null); };
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== "Escape") return;
      if (menu || cardMenu) { setMenu(null); setCardMenu(null); return; }
      if (confirmDelete) { setConfirmDelete(null); return; }
      if (sidebarOpen && window.innerWidth < WIDE) setSidebarOpen(false);
    };
    document.addEventListener("click", onClick);
    document.addEventListener("keydown", onKey);
    return () => { document.removeEventListener("click", onClick); document.removeEventListener("keydown", onKey); };
  }, [menu, cardMenu, confirmDelete, sidebarOpen]);

  // ---- actions -----------------------------------------------------------
  const targetN = () => currentN ?? viewN ?? paragraphs[0]?.number ?? 1;
  const requireLogin = () => {
    if (signedIn) return false;
    if (mismatch) { toast("Erst das Konto klären (Hinweis oben)."); return true; }
    toast("Dafür bitte anmelden.");
    navigate(loginHref);
    return true;
  };

  function jumpTo(n: number) {
    setCurrentN(n);
    scrollToN(n);
    if (window.innerWidth < WIDE) setSidebarOpen(false);
  }

  function openComment(c: Comment) {
    const d = draftOf(c);
    setEditing({ type: "comment", draft: d, baseline: d });
    setEditError(null);
    setSidebarOpen(true);
    setTab("edit");
  }

  function newComment(n: number, quote = "", to = n) {
    if (requireLogin()) return;
    const end = Math.max(n, to);
    const d: Draft = {
      id: null, version: 0, title: `Kommentar zu ${end > n ? rangeLabel(n, end) : `${n}|`}`,
      content: quote ? `„${quote}“\n\n` : "", from: n, to: end, anchorStatus: "ok",
    };
    setEditing({ type: "comment", draft: d, baseline: { ...d, title: "", content: "" } });
    setEditError(null);
    setSidebarOpen(true);
    setTab("edit");
    setTimeout(() => {
      const t = document.getElementById("edText") as HTMLTextAreaElement | null;
      if (t) { t.focus(); t.selectionStart = t.value.length; }
    }, 50);
  }

  function openProtocol() {
    if (requireLogin()) return;
    setEditing({ type: "protocol" });
    setSidebarOpen(true);
    setTab("edit");
    setProtocol(null);
    if (chapter) {
      api.protocol(chapter.source_id, chapter.segment_index)
        .then((r) => setProtocol(r.entries))
        .catch((e) => { setProtocol([]); toast(`Protokoll: ${e.message}`); });
    }
  }

  function closeEditor() { setEditing(null); setTab("list"); setEditError(null); }

  async function saveComment() {
    if (!chapter || editing?.type !== "comment") return;
    const { draft, baseline } = editing;
    setSaving(true); setEditError(null);
    try {
      let saved: Comment;
      if (!draft.id) {
        saved = await api.createComment(draft.from == null
          ? { title: draft.title.trim() || null, content: draft.content, source_id: chapter.source_id, segment_index: chapter.segment_index }
          : { title: draft.title.trim() || null, content: draft.content, from_paragraph_id: idOf(draft.from), to_paragraph_id: idOf(draft.to) });
      } else {
        const body: Record<string, unknown> = { expected_version: draft.version };
        if (draft.title.trim() !== baseline.title.trim()) body.title = draft.title.trim() || null;
        if (draft.content !== baseline.content) body.content = draft.content;
        if (draft.from !== baseline.from || draft.to !== baseline.to) {
          if (draft.from == null) body.remove_paragraphs = true;
          else { body.from_paragraph_id = idOf(draft.from); body.to_paragraph_id = idOf(draft.to); }
        }
        saved = await api.updateComment(draft.id, body);
      }
      const d = draftOf(saved);
      setEditing({ type: "comment", draft: d, baseline: d });
      await reloadComments();
      toast("Gespeichert.");
    } catch (e) {
      if (e instanceof ApiError && e.status === 409) {
        setEditError({ text: "Der Kommentar wurde inzwischen geändert, etwa von Philo.", reload: true });
      } else {
        setEditError({ text: e instanceof Error ? e.message : String(e), reload: false });
      }
    } finally {
      setSaving(false);
    }
  }

  async function reloadEditing() {
    if (editing?.type !== "comment" || !editing.draft.id) return;
    const fresh = (await reloadComments()).find((c) => c.id === editing.draft.id);
    if (fresh) openComment(fresh); else closeEditor();
  }

  async function renameDone(c: Comment, value: string | null, viaBlur = false) {
    if (renameStarted.current === 0) return; // already finished (Enter, then blur on unmount)
    const title = value?.trim();
    // A blur right after opening (focus settling) must not end the edit.
    if (viaBlur && title === (c.title ?? "") && Date.now() - renameStarted.current < 400) return;
    renameStarted.current = 0;
    setRenaming(null);
    if (!title || title === (c.title ?? "")) return;
    try {
      await api.updateComment(c.id, { expected_version: c.version, title });
      await reloadComments();
    } catch (e) {
      toast(e instanceof ApiError && e.status === 409 ? "Inzwischen geändert. Bitte neu versuchen." : String(e));
      await reloadComments();
    }
  }

  async function deleteDone(c: Comment, yes: boolean) {
    setConfirmDelete(null);
    if (!yes) return;
    try {
      await api.deleteComment(c.id);
      if (editing?.type === "comment" && editing.draft.id === c.id) closeEditor();
      await reloadComments();
      toast("Kommentar gelöscht.");
    } catch (e) {
      toast(String(e));
    }
  }

  async function appendProtocol(text: string) {
    if (!chapter) return false;
    const pid = idOf(currentN);
    try {
      await api.appendProtocol({ source_id: chapter.source_id, segment: String(chapter.segment_index), content: text, from_paragraph_id: pid });
      const r = await api.protocol(chapter.source_id, chapter.segment_index);
      setProtocol(r.entries);
      toast("Eintrag angehängt.");
      return true;
    } catch (e) {
      toast(String(e));
      return false;
    }
  }

  // K7: create a handoff and pass it to claude.ai (or copy the prompt for other MCP clients).
  async function handoff(opts: { comment?: Comment; n?: number; to?: number; marked?: string | null }) {
    if (requireLogin() || !chapter) return;
    const client = getClient();
    const win = client === "claude" ? window.open("about:blank", "_blank") : null;
    try {
      const fromN = opts.comment ? opts.comment.from_paragraph_number : opts.n ?? null;
      const toN = opts.comment ? opts.comment.to_paragraph_number : opts.to ?? opts.n ?? null;
      const { id } = await api.createHandoff({
        from_paragraph_id: idOf(fromN), to_paragraph_id: idOf(toN),
        comment_id: opts.comment?.id ?? null, marked_text: opts.marked ?? null,
        return_url: window.location.href,
      });
      const prompt = opts.comment
        ? `Philo, lass uns meinen Kommentar „${opts.comment.title ?? ""}“ zu ${citation} bearbeiten. Handoff: ${id}`
        : `Philo, ich lese ${citation}, Abs. ${fromN === toN || toN == null ? fromN : `${fromN}–${toN}`}` +
          `${opts.marked ? " und habe eine Stelle markiert" : ""}. Handoff: ${id}`;
      if (client === "copy") {
        try { await navigator.clipboard.writeText(prompt); toast("Prompt kopiert – in den MCP-Client einfügen.", prompt); }
        catch { toast("Kopieren nicht möglich – Prompt:", prompt); }
        return;
      }
      const url = `https://claude.ai/new?q=${encodeURIComponent(prompt)}`;
      if (win) win.location.href = url;
      else toast(<>Übergabe an claude.ai · <a href={url} target="_blank" rel="noopener">öffnen</a></>, prompt);
    } catch (e) {
      win?.close();
      toast(`Übergabe fehlgeschlagen: ${e instanceof Error ? e.message : String(e)}`);
    }
  }

  // ---- render --------------------------------------------------------------
  if (loadError) return <div className="error-box">{loadError}</div>;
  if (!chapter) return <div className="loading">Lade …</div>;

  const openId = editing?.type === "comment" ? editing.draft.id : null;
  const menuHead = (sel: Sel | null): ReactNode => {
    if (sel) {
      const short = sel.text.length > 70 ? sel.text.slice(0, 70) + " …" : sel.text;
      return <>Auswahl in {sel.to > sel.n ? rangeLabel(sel.n, sel.to) : `${sel.n}|`}: <q>{short}</q></>;
    }
    const n = targetN();
    return <>{n}| · {firstWords(paragraphs.find((p) => p.number === n)?.html ?? "", 5)}</>;
  };
  const title = chapter.lecture?.title || chapter.segment_title || chapter.source_title;
  const meta = isLecture
    ? [chapter.lecture?.place, chapter.lecture?.date_display].filter(Boolean).join(", ")
    : chapter.segment_title && chapter.source_title !== chapter.segment_title ? chapter.source_title : "";

  return (
    <>
      <ReaderHeader chapter={chapter} count={comments.length} sidebarOpen={sidebarOpen}
                    onToggleSidebar={() => setSidebarOpen((o) => !o)} menuOpen={!!menu}
                    onMenu={(x, y) => setMenu(menu ? null : { x, y, sel: null })} />

      {mismatch && session && (
        <div className="account-banner" role="alert">
          <span>
            Dieser Link kommt aus Claude mit einem <b>anderen Philo-Konto</b> als dem hier angemeldeten
            ({session.user.email}). Kommentare, Protokoll und Übergaben sind gesperrt, damit nichts im falschen Konto landet.
          </span>
          <span className="account-banner-actions">
            <button className="btn primary" onClick={async () => { await supabase?.auth.signOut(); navigate(loginHref); }}>
              Abmelden und anders anmelden
            </button>
            <button className="btn" onClick={acceptAccount}>Mit diesem Konto weiter</button>
          </span>
        </div>
      )}
      <aside className="sidebar" ref={sidebarRef} aria-label="Kommentare und Bearbeiten">
        <div className="tabs" role="tablist">
          <button className="tab" role="tab" aria-selected={tab === "list"} title="Kommentare" onClick={() => setTab("list")}>
            <Bubble /><span>Kommentare</span>
          </button>
          {editing && (
            <button className="tab" role="tab" aria-selected={tab === "edit"} title="Bearbeiten"
                    onClick={(e) => { if ((e.target as HTMLElement).classList.contains("x")) closeEditor(); else setTab("edit"); }}>
              <Pen /><span>{editing.type === "protocol" ? "Protokoll" : "Bearbeiten"}</span>
              <span className="x" title="Schließen">×</span>
            </button>
          )}
        </div>
        {tab === "list" && (
          <CommentList paragraphs={paragraphs} comments={comments} currentN={currentN} viewN={viewN} openId={openId}
                       renaming={renaming} confirmDelete={confirmDelete} signedIn={signedIn} loginHref={loginHref}
                       wholeLabel={wholeLabel} onJump={jumpTo} onOpen={openComment}
                       onCardMenu={(e, c, key) => {
                         setMenu(null);
                         const r = e.currentTarget.getBoundingClientRect();
                         setCardMenu({ x: r.left, y: r.bottom + 4, comment: c, key });
                       }}
                       onRenameDone={renameDone} onDelete={deleteDone} />
        )}
        {tab === "edit" && (
          <div className="panel" id="panel-edit">
            {editing?.type === "comment" && (
              <CommentEditor paragraphs={paragraphs} draft={editing.draft} saving={saving} wholeLabel={wholeLabel}
                             dirty={!editing.draft.id || !sameDraft(editing.draft, editing.baseline)}
                             error={editError?.text ?? null} onReload={editError?.reload ? reloadEditing : null}
                             targetN={targetN()}
                             onChange={(d) => setEditing({ ...editing, draft: d })}
                             onSave={saveComment} onClose={closeEditor}
                             onPhilo={() => {
                               const c = comments.find((x) => x.id === editing.draft.id);
                               if (c) handoff({ comment: c });
                             }} />
            )}
            {editing?.type === "protocol" && (
              <ProtocolPanel entries={protocol} citation={citation} paragraphs={paragraphs}
                             onAppend={appendProtocol} onClose={closeEditor} onJump={jumpTo} />
            )}
          </div>
        )}
      </aside>
      <div className="backdrop" onClick={() => setSidebarOpen(false)} />

      <div className="layout">
        <main className="book-card" id="text" ref={mainRef}
              onClick={(e) => {
                const t = e.target as HTMLElement;
                const ref = t.closest<HTMLAnchorElement>("a.page-ref");
                if (ref) {
                  e.preventDefault();
                  const pid = ref.getAttribute("href")?.split("/").pop();
                  if (pid) navigate(`/p/${pid}`);
                  return;
                }
                const p = t.closest<HTMLElement>(".book-paragraph");
                if (!p || t.closest("a, button") || String(window.getSelection() ?? "")) return;
                const n = Number(p.dataset.n);
                setCurrentN(currentN === n ? null : n);
              }}
              onContextMenu={(e) => {
                const p = (e.target as HTMLElement).closest<HTMLElement>(".book-paragraph");
                if (!p) return;
                e.preventDefault();
                const sel = currentSelection();
                if (!sel) setCurrentN(Number(p.dataset.n));
                setCardMenu(null);
                setMenu({ x: e.clientX, y: e.clientY, sel });
              }}>
          <h1>{title}</h1>
          {meta && <p className="book-meta">{meta}</p>}
          {paragraphs.map((p) => {
            const cs = signedIn ? comments.filter((c) => commentCovers(c, p.number)) : [];
            return (
              <p key={p.id} id={p.id} data-n={p.number}
                 className={"book-paragraph" + (p.number === currentN ? " is-current" : "")}>
                <a className="p-num" href={`#${p.id}`}>{p.number}|</a>
                <span dangerouslySetInnerHTML={{ __html: p.html }} />
                {cs.length > 0 ? (
                  <button type="button" className="c-mark" title={`${cs.length} ${cs.length === 1 ? "Kommentar" : "Kommentare"}`}
                          onClick={(e: RMouseEvent) => {
                            e.stopPropagation();
                            setSidebarOpen(true); setTab("list"); setCurrentN(p.number); scrollToN(p.number);
                          }}>
                    <Bubble w={2} />{cs.length}
                  </button>
                ) : (
                  <button type="button" className="c-mark c-add" title="Kommentar anlegen" aria-label="Kommentar anlegen"
                          onClick={(e: RMouseEvent) => { e.stopPropagation(); newComment(p.number); }}>
                    <Plus />
                  </button>
                )}
              </p>
            );
          })}
        </main>
      </div>

      {menu && (
        <ContextMenu pos={menu} head={menuHead(menu.sel)} selection={!!menu.sel}
                     onAsk={() => {
                       const sel = menu.sel; setMenu(null);
                       handoff(sel ? { n: sel.n, to: sel.to, marked: sel.text } : { n: targetN() });
                     }}
                     onComment={() => {
                       const sel = menu.sel; setMenu(null);
                       if (sel) newComment(sel.n, sel.text, sel.to); else newComment(targetN());
                     }}
                     onProtocol={() => { setMenu(null); openProtocol(); }} />
      )}
      {cardMenu && (
        <CardMenu pos={cardMenu} title={cardMenu.comment.title ?? "Ohne Titel"}
                  onRename={() => { renameStarted.current = Date.now(); setRenaming(cardMenu.key); setCardMenu(null); }}
                  onPhilo={() => { const c = cardMenu.comment; setCardMenu(null); handoff({ comment: c }); }}
                  onDelete={() => { setConfirmDelete(cardMenu.key); setCardMenu(null); }} />
      )}
      <button className={"sel-btn" + (selBtn ? " show" : "")} style={selBtn ? { left: selBtn.x, top: selBtn.y } : undefined}
              title="Menü zur Auswahl"
              onMouseDown={(e) => e.preventDefault()}
              onClick={(e) => {
                e.stopPropagation();
                const r = e.currentTarget.getBoundingClientRect();
                setMenu({ x: r.left, y: r.bottom + 4, sel: currentSelection() });
              }}>⋯ Auswahl</button>
    </>
  );
}
