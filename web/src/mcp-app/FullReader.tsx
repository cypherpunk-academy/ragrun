// Fullscreen view of the MCP App reader: whole text and comments to read (Philo keeps the protocol).
// Writing goes through Claude ("Neuer Kommentar …" with a marked paragraph); the reader only
// renames and deletes. Reuses the web reader's Sidebar and Menus; data comes through the host bridge.
import { useCallback, useEffect, useMemo, useRef, useState, type MouseEvent as RMouseEvent, type ReactNode } from "react";
import { firstWords } from "../lib/format";
import type { Comment, NavEntry } from "../lib/types";
import { CardMenu, ContextMenu } from "../reader/Menus";
import { CommentEditor, CommentList, commentCovers, type Draft } from "../reader/Sidebar";
import { Bubble, Dots, Plus } from "../reader/icons";
import { rangeLabel } from "../lib/format";
import { app, notes, ToolError, type ReaderChapter, type SourceRef } from "./bridge";
import type { CatalogEntry } from "./Catalog";

type MenuState = { x: number; y: number } | null;
type CardMenuState = { x: number; y: number; comment: Comment; key: string } | null;

function draftOf(c: Comment): Draft {
  return {
    id: c.id, version: c.version, title: c.title ?? "", content: c.content ?? "",
    from: c.from_paragraph_number, to: c.to_paragraph_number, anchorStatus: c.anchor_status,
  };
}
const sameDraft = (a: Draft, b: Draft) =>
  a.title.trim() === b.title.trim() && a.content === b.content && a.from === b.from && a.to === b.to;

const WIDE = 1100;
/** Comments change in the chat (Philo writes them): the reader asks again this often while visible. */
const REFRESH_MS = 15000;

type Props = {
  /** Sources of an answer (open_reader with refs): a bar to jump between them. */
  refs: SourceRef[];
  chapter: ReaderChapter | null;
  error: string | null;
  currentId: string | null;
  /** Bumped on every explicit jump (open, go_to_paragraph, list click): scroll there. */
  jump: { id: string; seq: number } | null;
  busy: "browser" | "philo" | null;
  notice: string | null;
  height?: number;
  citation: string;
  onSelect: (id: string | null) => void;
  onJump: (id: string) => void;
  onGoTo: (paragraphId: string) => void;
  onTurn: (nav: NavEntry) => void;
  /** Author or series page in place of the text. */
  onCatalog: (entry: CatalogEntry) => void;
  onNotice: (text: string | null) => void;
};

export default function FullReader(props: Props) {
  const { chapter, currentId, jump, onNotice } = props;
  const [comments, setComments] = useState<Comment[]>([]);
  const [viewN, setViewN] = useState(1);
  const [sidebarOpen, setSidebarOpen] = useState(() => window.innerWidth >= WIDE);
  const [expandedId, setExpandedId] = useState<string | null>(null);
  const [renaming, setRenaming] = useState<string | null>(null);
  const [confirmDelete, setConfirmDelete] = useState<string | null>(null);
  const [menu, setMenu] = useState<MenuState>(null);
  const [cardMenu, setCardMenu] = useState<CardMenuState>(null);
  /** One comment in the web reader's editor (no format buttons); saving closes it and shows the card. */
  const [editing, setEditing] = useState<{ draft: Draft; baseline: Draft } | null>(null);
  const [saving, setSaving] = useState(false);
  const [editError, setEditError] = useState<string | null>(null);
  const [refsOpen, setRefsOpen] = useState(true);
  const scrollRef = useRef<HTMLDivElement>(null);
  const mainRef = useRef<HTMLElement>(null);
  const barRef = useRef<HTMLElement>(null);
  const refsRef = useRef<HTMLElement>(null);
  const renameStarted = useRef(0);

  const paragraphs = useMemo(() => chapter?.paragraphs ?? [], [chapter]);
  const idOf = useCallback((n: number | null) => paragraphs.find((p) => p.number === n)?.id ?? null, [paragraphs]);
  const currentN = paragraphs.find((p) => p.id === currentId)?.number ?? null;
  const isLecture = chapter?.source_type === "lecture";
  const wholeLabel = isLecture ? "Ganzer Vortrag" : "Ganzes Kapitel";
  const message = (e: unknown) => (e instanceof Error ? e.message : String(e));

  // ---- comments of this chapter ---------------------------------------------
  const reloadComments = useCallback(async () => {
    if (!chapter) { setComments([]); return; }
    const { comments } = await notes.comments(chapter.source_id, chapter.segment_index);
    setComments(comments);
  }, [chapter]);

  useEffect(() => {
    setConfirmDelete(null); setRenaming(null); setExpandedId(null); setEditing(null);
    reloadComments().catch((e) => onNotice(`Kommentare: ${message(e)}`));
  }, [reloadComments, onNotice]);

  // Philo writes in the chat; the reader only learns of it by asking. Ask when the user comes
  // back to the reader (pointer, touch, focus, visible again) and every 15 s while it is visible,
  // sidebar open or not: the count and the marks in the text must be right too.
  const lastRefresh = useRef(0);
  useEffect(() => {
    const refresh = (force = false) => {
      if (document.visibilityState === "hidden") return;
      if (!force && Date.now() - lastRefresh.current < 2000) return;
      lastRefresh.current = Date.now();
      reloadComments().catch(() => undefined);
    };
    const onEnter = () => refresh();
    const timer = setInterval(() => refresh(true), REFRESH_MS);
    document.documentElement.addEventListener("pointerenter", onEnter);
    document.addEventListener("touchstart", onEnter, { passive: true });
    window.addEventListener("focus", onEnter);
    document.addEventListener("visibilitychange", onEnter);
    return () => {
      clearInterval(timer);
      document.documentElement.removeEventListener("pointerenter", onEnter);
      document.removeEventListener("touchstart", onEnter);
      window.removeEventListener("focus", onEnter);
      document.removeEventListener("visibilitychange", onEnter);
    };
  }, [reloadComments]);

  useEffect(() => {
    if (sidebarOpen) reloadComments().catch(() => undefined);
  }, [sidebarOpen, reloadComments]);

  // ---- layout: header height for the fixed sidebar, sidebar class ----
  useEffect(() => {
    const root = document.documentElement.style;
    const measure = () => {
      const bar = (refsRef.current?.isConnected ? refsRef.current : null) ?? barRef.current;
      if (bar) root.setProperty("--header-height", `${bar.getBoundingClientRect().bottom}px`);
      root.setProperty("--dock-height", "0px"); // no dock: the text runs to the bottom
    };
    measure();
    const ro = new ResizeObserver(measure);
    if (barRef.current) ro.observe(barRef.current);
    if (refsRef.current) ro.observe(refsRef.current);
    window.addEventListener("resize", measure);
    return () => { ro.disconnect(); window.removeEventListener("resize", measure); };
  }, [refsOpen, props.refs.length]);

  useEffect(() => {
    document.body.classList.toggle("sidebar-open", sidebarOpen);
    return () => document.body.classList.remove("sidebar-open");
  }, [sidebarOpen]);

  // ---- scrolling ---------------------------------------------------------
  const paraEl = (n: number) => mainRef.current?.querySelector<HTMLElement>(`[data-n="${n}"]`) ?? null;
  const scrollToEl = (el: HTMLElement | null, behavior: ScrollBehavior = "smooth") => {
    const box = scrollRef.current;
    if (!el || !box) return;
    box.scrollTo({ top: el.getBoundingClientRect().top - box.getBoundingClientRect().top + box.scrollTop - 16, behavior });
  };

  // A new chapter starts at the top; a pending jump (below, one frame later) wins.
  useEffect(() => { scrollRef.current?.scrollTo({ top: 0 }); }, [chapter]);

  // Explicit jumps scroll and flash; selecting a paragraph by tapping does not move the text.
  useEffect(() => {
    if (!jump) return;
    requestAnimationFrame(() => {
      const el = document.getElementById(jump.id);
      if (!el) return;
      scrollToEl(el, "auto");
      // The book font arrives late and moves the text: scroll again once, unless the user scrolled.
      const box = scrollRef.current;
      const at = box?.scrollTop;
      void document.fonts?.ready.then(() => { if (box && box.scrollTop === at) scrollToEl(el, "auto"); });
      el.classList.remove("is-flash"); void el.offsetWidth; el.classList.add("is-flash");
    });
  }, [jump, chapter]);

  useEffect(() => {
    const box = scrollRef.current;
    if (!box) return;
    const onScroll = () => {
      const top = box.getBoundingClientRect().top + 8;
      let best = paragraphs[0]?.number ?? 1;
      for (const p of paragraphs) {
        const el = paraEl(p.number);
        if (el && el.getBoundingClientRect().bottom > top) { best = p.number; break; }
      }
      setViewN(best);
    };
    onScroll();
    box.addEventListener("scroll", onScroll, { passive: true });
    return () => box.removeEventListener("scroll", onScroll);
  }, [paragraphs]);

  // ---- close menus: click outside, Esc -------------------------------------
  useEffect(() => {
    const onClick = () => { setMenu(null); setCardMenu(null); };
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== "Escape") return;
      if (menu || cardMenu) { setMenu(null); setCardMenu(null); return; }
      if (confirmDelete) { setConfirmDelete(null); return; }
      if (editing) { if (sameDraft(editing.draft, editing.baseline)) setEditing(null); return; }
      if (sidebarOpen && window.innerWidth < WIDE) setSidebarOpen(false);
    };
    document.addEventListener("click", onClick);
    document.addEventListener("keydown", onKey);
    return () => { document.removeEventListener("click", onClick); document.removeEventListener("keydown", onKey); };
  }, [menu, cardMenu, confirmDelete, sidebarOpen, editing]);

  // ---- actions -------------------------------------------------------------
  const targetN = () => currentN ?? viewN ?? paragraphs[0]?.number ?? 1;

  function jumpTo(n: number) {
    const id = idOf(n);
    if (id) props.onJump(id);
    if (window.innerWidth < WIDE) setSidebarOpen(false);
  }

  async function renameDone(c: Comment, value: string | null, viaBlur = false) {
    if (renameStarted.current === 0) return;
    const title = value?.trim();
    if (viaBlur && title === (c.title ?? "") && Date.now() - renameStarted.current < 400) return;
    renameStarted.current = 0;
    setRenaming(null);
    if (!title || title === (c.title ?? "")) return;
    try {
      await notes.save({ comment_id: c.id, expected_version: c.version, title, fields: ["title"] });
    } catch (e) {
      onNotice(e instanceof ToolError && e.code === "conflict" ? "Inzwischen geändert. Bitte neu versuchen." : message(e));
    }
    await reloadComments().catch(() => undefined);
  }

  function startEdit(c: Comment) {
    setCardMenu(null);
    setSidebarOpen(true);
    setEditError(null);
    const d = draftOf(c);
    setEditing({ draft: d, baseline: d });
  }

  function newComment(n: number) {
    setCardMenu(null);
    setSidebarOpen(true);
    setEditError(null);
    const d: Draft = { id: null, version: 0, title: `Kommentar zu ${rangeLabel(n, n)}`, content: "", from: n, to: n, anchorStatus: "ok" };
    setEditing({ draft: d, baseline: { ...d, title: "", content: "" } });
    setTimeout(() => {
      const t = document.getElementById("edText") as HTMLTextAreaElement | null;
      if (t) t.focus();
    }, 50);
  }

  async function saveEdit() {
    if (!editing) return;
    const { draft, baseline } = editing;
    if (!draft.id) {
      if (!draft.content.trim()) { setEditError("Bitte einen Text eingeben."); return; }
      setSaving(true); setEditError(null);
      try {
        const saved = await notes.save(draft.from == null
          ? { title: draft.title.trim() || null, content: draft.content, source_id: chapter?.source_id, segment_index: chapter?.segment_index }
          : { title: draft.title.trim() || null, content: draft.content, from_paragraph_id: idOf(draft.from), to_paragraph_id: idOf(draft.to ?? draft.from) });
        setEditing(null);
        setExpandedId(saved.id);
        await reloadComments().catch(() => undefined);
      } catch (e) {
        setEditError(message(e));
      } finally {
        setSaving(false);
      }
      return;
    }
    if (sameDraft(draft, baseline)) { setEditing(null); return; }
    const fields: string[] = [];
    const args: Record<string, unknown> = { comment_id: draft.id, expected_version: draft.version };
    if (draft.title.trim() !== baseline.title.trim()) { fields.push("title"); args.title = draft.title.trim() || null; }
    if (draft.content !== baseline.content) { fields.push("content"); args.content = draft.content; }
    if (draft.from !== baseline.from || draft.to !== baseline.to) {
      fields.push("paragraphs");
      if (draft.from == null) args.remove_paragraphs = true;
      else { args.from_paragraph_id = idOf(draft.from); args.to_paragraph_id = idOf(draft.to ?? draft.from); }
    }
    setSaving(true); setEditError(null);
    try {
      await notes.save({ ...args, fields });
      setEditing(null);
      setExpandedId(draft.id); // the result, as Markdown
      await reloadComments().catch(() => undefined);
    } catch (e) {
      setEditError(e instanceof ToolError && e.code === "conflict"
        ? "Der Kommentar wurde inzwischen geändert, etwa von Philo."
        : message(e));
    } finally {
      setSaving(false);
    }
  }

  async function reloadEditing() {
    if (!editing?.draft.id) return;
    const { comments: fresh } = chapter ? await notes.comments(chapter.source_id, chapter.segment_index) : { comments: [] };
    setComments(fresh);
    const c = fresh.find((x) => x.id === editing.draft.id);
    setEditError(null);
    if (c) startEdit(c); else setEditing(null);
  }

  async function deleteDone(c: Comment, yes: boolean) {
    setConfirmDelete(null);
    if (!yes) return;
    try {
      await notes.remove(c.id);
      if (expandedId === c.id) setExpandedId(null);
      await reloadComments();
      onNotice("Kommentar gelöscht.");
    } catch (e) {
      onNotice(message(e));
    }
  }

  // Links in comments open through the host (the view itself may not navigate).
  function openMarkdownLink(e: RMouseEvent) {
    const a = (e.target as HTMLElement).closest<HTMLAnchorElement>(".md a[href]");
    if (!a) return;
    e.preventDefault();
    e.stopPropagation();
    void app.openLink({ url: a.href }).catch(() => undefined);
  }

  // ---- render --------------------------------------------------------------
  const menuHead = (): ReactNode => {
    const n = targetN();
    return <>{n}| · {firstWords(paragraphs.find((p) => p.number === n)?.html ?? "", 5)}</>;
  };
  const title = chapter ? chapter.lecture?.title || chapter.segment_title || chapter.source_title : "";
  const meta = chapter
    ? isLecture
      ? [chapter.lecture?.place, chapter.lecture?.date_display].filter(Boolean).join(", ")
      : chapter.segment_title && chapter.source_title !== chapter.segment_title ? chapter.source_title : ""
    : "";
  const parts = chapter ? [...chapter.header.leading, ...chapter.header.tail] : [];

  return (
    <div className="mr mr-full" style={props.height ? { height: props.height } : undefined}>
      <header className="mr-bar" ref={barRef}>
        <button type="button" className="mr-arrow mr-icon" aria-expanded={sidebarOpen} title="Kommentare"
                aria-label={`Kommentare (${comments.length})`} onClick={() => setSidebarOpen((o) => !o)}>
          <Bubble /><span className="badge">{comments.length}</span>
        </button>
        <button type="button" className="mr-arrow" disabled={!chapter?.prev} onClick={() => props.onTurn(chapter?.prev ?? null)}
                title={chapter?.prev ? `Zurück: ${chapter.prev.title ?? ""}` : undefined} aria-label="Zurück">‹</button>
        <div className="mr-bar-text">
          <p className="book-header-line">
            {parts.map((part, i) => {
              const author = chapter?.author;
              const isAuthor = i === 0 && !!author && part === author.name;
              return (
                <span key={i}>{i > 0 && <span className="book-header-sep">·</span>}
                  {isAuthor ? (
                    <button type="button" className="book-header-keep book-header-link book-header-author mr-link"
                            onClick={() => props.onCatalog({
                              pathname: `/autor/${author!.slug}`,
                              state: { from: chapter!.source_id, series: chapter!.header.second_line?.series_id },
                            })}>{part}</button>
                  ) : <span className="book-header-keep">{part}</span>}
                </span>
              );
            })}
          </p>
          {chapter?.header.second_line && (
            <p className="book-header-secondary">
              <button type="button" className="book-header-link mr-link"
                      onClick={() => props.onCatalog({
                        pathname: `/reihe/${encodeURIComponent(chapter.header.second_line!.series_id)}`,
                        state: { from: chapter.source_id, segment: chapter.segment_index },
                      })}>
                <span className="book-header-secondary-prefix">{chapter.header.second_line.label}:</span>{" "}
                <span className="book-header-secondary-title">{chapter.header.second_line.title}</span>
              </button>
            </p>
          )}
        </div>
        <button type="button" className="mr-arrow" disabled={!chapter?.next} onClick={() => props.onTurn(chapter?.next ?? null)}
                title={chapter?.next ? `Weiter: ${chapter.next.title ?? ""}` : undefined} aria-label="Weiter">›</button>
        <button type="button" className="mr-arrow mr-icon" aria-haspopup="menu" aria-expanded={!!menu} title="Menü" aria-label="Menü"
                onClick={(e) => {
                  e.stopPropagation();
                  const r = e.currentTarget.getBoundingClientRect();
                  setCardMenu(null);
                  setMenu(menu ? null : { x: r.right - 260, y: r.bottom + 6 });
                }}>
          <Dots />
        </button>
      </header>

      {props.refs.length > 0 && refsOpen && (
        <nav className="mr-refs" aria-label="Belege" ref={refsRef}>
          <span className="mr-refs-label">Belege</span>
          {props.refs.map((r) => (
            <button key={r.n} type="button" className="mr-ref" title={r.zitierform}
                    aria-current={r.paragraph_id === currentId ? "true" : undefined}
                    onClick={() => props.onGoTo(r.paragraph_id)}>
              {r.n}
            </button>
          ))}
          <button type="button" className="mr-ref-close" title="Belege ausblenden" aria-label="Belege ausblenden"
                  onClick={() => setRefsOpen(false)}>×</button>
        </nav>
      )}

      <aside className="sidebar" aria-label="Kommentare" onClickCapture={openMarkdownLink}>
        <div className="tabs" role="tablist">
          <button className="tab" role="tab" aria-selected>
            <Bubble /><span>Kommentare</span>
          </button>
        </div>
        {editing ? (
          <CommentEditor paragraphs={paragraphs} draft={editing.draft} saving={saving} wholeLabel={wholeLabel}
                         dirty={!editing.draft.id || !sameDraft(editing.draft, editing.baseline)} toolbar={false}
                         error={editError} onReload={editError ? reloadEditing : null}
                         targetN={targetN()}
                         onChange={(d) => setEditing({ ...editing, draft: d })}
                         onSave={() => void saveEdit()} onClose={() => { setEditing(null); setEditError(null); }} />
        ) : (
        <CommentList paragraphs={paragraphs} comments={comments} currentN={currentN} viewN={viewN}
                     openId={expandedId} expandedId={expandedId}
                     emptyText="Noch keine Kommentare. Absatz antippen und Philo im Chat sagen, was du notieren willst."
                     renaming={renaming} confirmDelete={confirmDelete} signedIn loginReturn=""
                     wholeLabel={wholeLabel} onJump={jumpTo}
                     onOpen={(c) => setExpandedId((id) => (id === c.id ? null : c.id))}
                     onCardMenu={(e, c, key) => {
                       setMenu(null);
                       const r = e.currentTarget.getBoundingClientRect();
                       setCardMenu({ x: r.left, y: r.bottom + 4, comment: c, key });
                     }}
                     onRenameDone={renameDone} onDelete={deleteDone} />
        )}
      </aside>
      <div className="backdrop" onClick={() => setSidebarOpen(false)} />

      <div className="mr-scroll" ref={scrollRef}>
        {props.error && <p className="mr-error">{props.error}</p>}
        {!chapter && !props.error && <div className="mr-skeleton" aria-label="Lädt" />}
        {chapter && (
          <main className="book-card" ref={mainRef}
                onClick={(e) => {
                  const t = e.target as HTMLElement;
                  const ref = t.closest<HTMLAnchorElement>("a.page-ref");
                  if (ref) {
                    e.preventDefault();
                    const pid = ref.getAttribute("href")?.split("/").pop();
                    if (pid) props.onGoTo(pid);
                    return;
                  }
                  const p = t.closest<HTMLElement>(".book-paragraph");
                  if (!p || t.closest("a, button") || String(window.getSelection() ?? "")) return;
                  props.onSelect(currentId === p.id ? null : p.id);
                }}
                onContextMenu={(e) => {
                  const p = (e.target as HTMLElement).closest<HTMLElement>(".book-paragraph");
                  if (!p || String(window.getSelection() ?? "")) return;
                  e.preventDefault();
                  props.onSelect(p.id);
                  setCardMenu(null);
                  setMenu({ x: e.clientX, y: e.clientY });
                }}>
            <h1>{title}</h1>
            {meta && <p className="book-meta">{meta}</p>}
            {paragraphs.map((p) => {
              const cs = comments.filter((c) => commentCovers(c, p.number));
              return (
                <p key={p.id} id={p.id} data-n={p.number}
                   className={"book-paragraph" + (p.id === currentId ? " is-current" : "")}>
                  <span className="p-num">{p.number}|</span> <span dangerouslySetInnerHTML={{ __html: p.html }} />
                  {cs.length > 0 ? (
                    <button type="button" className="c-mark" title={`${cs.length} ${cs.length === 1 ? "Kommentar" : "Kommentare"}`}
                            onClick={(e: RMouseEvent) => {
                              e.stopPropagation();
                              setSidebarOpen(true); props.onSelect(p.id);
                              if (cs.length === 1) setExpandedId(cs[0].id);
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
        )}
      </div>

      {props.notice && <p className="mr-notice mr-toast" role="status">{props.notice}</p>}

      {menu && (
        <ContextMenu pos={menu} head={menuHead()} selection={false} settings="app" />
      )}
      {cardMenu && (
        <CardMenu pos={cardMenu} title={cardMenu.comment.title ?? "Ohne Titel"}
                  onEdit={() => startEdit(cardMenu.comment)}
                  onRename={() => { renameStarted.current = Date.now(); setRenaming(cardMenu.key); setCardMenu(null); }}
                  onDelete={() => { setConfirmDelete(cardMenu.key); setCardMenu(null); }} />
      )}
    </div>
  );
}
