// Fullscreen view of the MCP App reader: whole text, context menu, comment sidebar, protocol.
// Reuses the web reader's components (Sidebar, Menus); data comes through the host bridge.
import { useCallback, useEffect, useMemo, useRef, useState, type MouseEvent as RMouseEvent, type ReactNode } from "react";
import { firstWords, rangeLabel } from "../lib/format";
import type { Comment, NavEntry, ProtocolEntry } from "../lib/types";
import { CardMenu, ContextMenu } from "../reader/Menus";
import { CommentEditor, CommentList, ProtocolPanel, commentCovers, type Draft } from "../reader/Sidebar";
import { Bubble, Dots, Pen, Plus } from "../reader/icons";
import { notes, ToolError, type ReaderChapter, type SourceRef } from "./bridge";

type Sel = { text: string; n: number; to: number };
type Editing = { type: "comment"; draft: Draft; baseline: Draft } | { type: "protocol" } | null;
type MenuState = { x: number; y: number; sel: Sel | null } | null;
type CardMenuState = { x: number; y: number; comment: Comment; key: string } | null;

/** What "Mit Philo besprechen" sends: a passage (optionally marked text) or a comment. */
export type Discuss = { n: number | null; to?: number | null; marked?: string | null } | { comment: Comment };

const WIDE = 1100;

function draftOf(c: Comment): Draft {
  return {
    id: c.id, version: c.version, title: c.title ?? "", content: c.content ?? "",
    from: c.from_paragraph_number, to: c.to_paragraph_number, anchorStatus: c.anchor_status,
  };
}
const sameDraft = (a: Draft, b: Draft) =>
  a.title.trim() === b.title.trim() && a.content === b.content && a.from === b.from && a.to === b.to;

type Props = {
  /** Sources of an answer (show_sources): a bar to jump between them. */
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
  onDiscuss: (d: Discuss) => void;
  onBrowser: () => void;
  onNotice: (text: string | null) => void;
};

export default function FullReader(props: Props) {
  const { chapter, currentId, jump, onNotice } = props;
  const [comments, setComments] = useState<Comment[]>([]);
  const [protocol, setProtocol] = useState<ProtocolEntry[] | null>(null);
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
  const [refsOpen, setRefsOpen] = useState(true);
  const [selBtn, setSelBtn] = useState<{ x: number; y: number } | null>(null);
  const scrollRef = useRef<HTMLDivElement>(null);
  const mainRef = useRef<HTMLElement>(null);
  const barRef = useRef<HTMLElement>(null);
  const refsRef = useRef<HTMLElement>(null);
  const dockRef = useRef<HTMLElement>(null);
  const renameStarted = useRef(0);

  const paragraphs = useMemo(() => chapter?.paragraphs ?? [], [chapter]);
  const idOf = useCallback((n: number | null) => paragraphs.find((p) => p.number === n)?.id ?? null, [paragraphs]);
  const currentN = paragraphs.find((p) => p.id === currentId)?.number ?? null;
  const isLecture = chapter?.source_type === "lecture";
  const wholeLabel = isLecture ? "Ganzer Vortrag" : "Ganzes Kapitel";

  // ---- comments of this chapter ------------------------------------------
  const reloadComments = useCallback(async () => {
    if (!chapter) { setComments([]); return [] as Comment[]; }
    const { comments } = await notes.comments(chapter.source_id, chapter.segment_index);
    setComments(comments);
    return comments;
  }, [chapter]);

  useEffect(() => {
    setEditing(null); setTab("list"); setProtocol(null); setConfirmDelete(null); setRenaming(null);
    reloadComments().catch((e) => onNotice(`Kommentare: ${e instanceof Error ? e.message : e}`));
  }, [reloadComments, onNotice]);

  // ---- layout: header/dock heights for the fixed sidebar, sidebar class ----
  useEffect(() => {
    const root = document.documentElement.style;
    const measure = () => {
      const bar = (refsRef.current?.isConnected ? refsRef.current : null) ?? barRef.current, dock = dockRef.current;
      if (bar) root.setProperty("--header-height", `${bar.getBoundingClientRect().bottom}px`);
      if (dock) root.setProperty("--dock-height", `${window.innerHeight - dock.getBoundingClientRect().top}px`);
    };
    measure();
    const ro = new ResizeObserver(measure);
    if (barRef.current) ro.observe(barRef.current);
    if (refsRef.current) ro.observe(refsRef.current);
    if (dockRef.current) ro.observe(dockRef.current);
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

  // ---- selection ---------------------------------------------------------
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
      const top = barRef.current?.getBoundingClientRect().bottom ?? 60;
      setSelBtn({ x: Math.min(window.innerWidth - 130, r.right + 6), y: Math.max(top + 6, r.top - 40) });
    };
    document.addEventListener("selectionchange", onSel);
    return () => document.removeEventListener("selectionchange", onSel);
  }, [currentSelection]);

  // ---- close menus: click outside, Esc -------------------------------------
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

  // ---- actions -------------------------------------------------------------
  const targetN = () => currentN ?? viewN ?? paragraphs[0]?.number ?? 1;
  const message = (e: unknown) => (e instanceof Error ? e.message : String(e));

  function jumpTo(n: number) {
    const id = idOf(n);
    if (id) props.onJump(id);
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
    setEditing({ type: "protocol" });
    setSidebarOpen(true);
    setTab("edit");
    setProtocol(null);
    if (chapter) {
      notes.protocol(chapter.source_id, chapter.segment_index)
        .then((r) => setProtocol(r.entries))
        .catch((e) => { setProtocol([]); onNotice(`Protokoll: ${message(e)}`); });
    }
  }

  function closeEditor() { setEditing(null); setTab("list"); setEditError(null); }

  async function saveComment() {
    if (!chapter || editing?.type !== "comment") return;
    const { draft, baseline } = editing;
    setSaving(true); setEditError(null);
    try {
      let args: Record<string, unknown>;
      if (!draft.id) {
        args = draft.from == null
          ? { title: draft.title.trim() || null, content: draft.content, source_id: chapter.source_id, segment_index: chapter.segment_index }
          : { title: draft.title.trim() || null, content: draft.content, from_paragraph_id: idOf(draft.from), to_paragraph_id: idOf(draft.to) };
      } else {
        const fields: string[] = [];
        args = { comment_id: draft.id, expected_version: draft.version };
        if (draft.title.trim() !== baseline.title.trim()) { fields.push("title"); args.title = draft.title.trim() || null; }
        if (draft.content !== baseline.content) { fields.push("content"); args.content = draft.content; }
        if (draft.from !== baseline.from || draft.to !== baseline.to) {
          if (draft.from == null) args.remove_paragraphs = true;
          else { fields.push("paragraphs"); args.from_paragraph_id = idOf(draft.from); args.to_paragraph_id = idOf(draft.to); }
        }
        args.fields = fields;
      }
      const saved = await notes.save(args);
      const d = draftOf(saved);
      setEditing({ type: "comment", draft: d, baseline: d });
      await reloadComments();
      onNotice("Gespeichert.");
    } catch (e) {
      if (e instanceof ToolError && e.code === "conflict") {
        setEditError({ text: "Der Kommentar wurde inzwischen geändert, etwa von Philo.", reload: true });
      } else {
        setEditError({ text: message(e), reload: false });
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

  async function deleteDone(c: Comment, yes: boolean) {
    setConfirmDelete(null);
    if (!yes) return;
    try {
      await notes.remove(c.id);
      if (editing?.type === "comment" && editing.draft.id === c.id) closeEditor();
      await reloadComments();
      onNotice("Kommentar gelöscht.");
    } catch (e) {
      onNotice(message(e));
    }
  }

  async function appendProtocol(text: string) {
    if (!chapter) return false;
    try {
      const r = await notes.protocol(chapter.source_id, chapter.segment_index, text, idOf(currentN));
      setProtocol(r.entries);
      onNotice("Eintrag angehängt.");
      return true;
    } catch (e) {
      onNotice(message(e));
      return false;
    }
  }

  // ---- render --------------------------------------------------------------
  const openId = editing?.type === "comment" ? editing.draft.id : null;
  const menuHead = (sel: Sel | null): ReactNode => {
    if (sel) {
      const short = sel.text.length > 70 ? sel.text.slice(0, 70) + " …" : sel.text;
      return <>Auswahl in {sel.to > sel.n ? rangeLabel(sel.n, sel.to) : `${sel.n}|`}: <q>{short}</q></>;
    }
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
            {parts.map((part, i) => (
              <span key={i}>{i > 0 && <span className="book-header-sep">·</span>}<span
                className={"book-header-keep" + (i === 0 && part === chapter?.author?.name ? " book-header-author" : "")}>{part}</span></span>
            ))}
          </p>
          {chapter?.header.second_line && (
            <p className="book-header-secondary">
              <span className="book-header-secondary-prefix">{chapter.header.second_line.label}:</span>{" "}
              <span className="book-header-secondary-title">{chapter.header.second_line.title}</span>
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
                  setMenu(menu ? null : { x: r.right - 260, y: r.bottom + 6, sel: null });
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

      <aside className="sidebar" aria-label="Kommentare und Bearbeiten">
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
                       renaming={renaming} confirmDelete={confirmDelete} signedIn loginReturn=""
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
                               if (c) props.onDiscuss({ comment: c });
                             }} />
            )}
            {editing?.type === "protocol" && (
              <ProtocolPanel entries={protocol} citation={props.citation} paragraphs={paragraphs}
                             onAppend={appendProtocol} onClose={closeEditor} onJump={jumpTo} />
            )}
          </div>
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
                  if (!p) return;
                  e.preventDefault();
                  const sel = currentSelection();
                  if (!sel) props.onSelect(p.id);
                  setCardMenu(null);
                  setMenu({ x: e.clientX, y: e.clientY, sel });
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
                              setSidebarOpen(true); setTab("list"); props.onSelect(p.id);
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

      <footer className="mr-actions mr-dock" ref={dockRef}>
        <button type="button" className="mr-btn" disabled={props.busy === "philo" || !chapter}
                onClick={() => props.onDiscuss({ n: currentN ?? viewN })}>
          Mit Philo besprechen
        </button>
        <button type="button" className="mr-btn" disabled={props.busy === "browser"} onClick={props.onBrowser}>
          Im Browser öffnen
        </button>
      </footer>
      {props.notice && <p className="mr-notice mr-toast" role="status">{props.notice}</p>}

      {menu && (
        <ContextMenu pos={menu} head={menuHead(menu.sel)} selection={!!menu.sel} settings="app"
                     onAsk={() => {
                       const sel = menu.sel; setMenu(null);
                       props.onDiscuss(sel ? { n: sel.n, to: sel.to, marked: sel.text } : { n: targetN() });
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
                  onPhilo={() => { const c = cardMenu.comment; setCardMenu(null); props.onDiscuss({ comment: c }); }}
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
    </div>
  );
}
