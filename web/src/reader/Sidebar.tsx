import { useEffect, useRef, useState, type MouseEvent } from "react";
import { ClaudeLoginButton } from "../pages/ClaudeLogin";
import "@github/markdown-toolbar-element";
import type { Comment, Paragraph, ProtocolEntry } from "../lib/types";
import { firstWords, fmtDate, rangeLabel } from "../lib/format";
import { Markdown } from "../lib/markdown";
import { Hamburger } from "./icons";

export type Draft = {
  id: string | null; // null: not saved yet
  version: number;
  title: string;
  content: string;
  from: number | null;
  to: number | null;
  anchorStatus: string;
};

export const commentCovers = (c: Comment, n: number) =>
  c.from_paragraph_number != null && c.to_paragraph_number != null &&
  c.from_paragraph_number <= n && n <= c.to_paragraph_number;

// ---------------------------------------------------------------------------
// Comment list (tab "Kommentare")
// ---------------------------------------------------------------------------

type ListProps = {
  paragraphs: Paragraph[];
  comments: Comment[];
  currentN: number | null;
  viewN: number;
  openId: string | null;
  /** Comment shown in full (reader inside Claude: a tap unfolds the card, there is no editor). */
  expandedId?: string | null;
  /** Text when there are no comments. */
  emptyText?: string;
  renaming: string | null;
  confirmDelete: string | null;
  signedIn: boolean;
  loginReturn: string;
  wholeLabel: string;
  onJump: (n: number) => void;
  onOpen: (c: Comment) => void;
  onCardMenu: (e: MouseEvent<HTMLButtonElement>, c: Comment, key: string) => void;
  onRenameDone: (c: Comment, value: string | null, viaBlur?: boolean) => void;
  onDelete: (c: Comment, yes: boolean) => void;
};

export function CommentList(props: ListProps) {
  const { paragraphs, comments, currentN, viewN, signedIn } = props;
  const panel = useRef<HTMLDivElement>(null);
  const whole = comments.filter((c) => c.from_paragraph_number == null);
  const withComments = paragraphs.filter((p) => comments.some((c) => commentCovers(c, p.number)));
  const rows = withComments.map((p) => p.number);
  const anchor = [...rows].reverse().find((n) => n <= viewN) ?? null;

  // The list has no scrollbar of its own: it follows the text (top paragraph on top).
  useEffect(() => {
    const el = panel.current;
    if (!el) return;
    const row = anchor != null ? el.querySelector<HTMLElement>(`.p-row[data-n="${anchor}"]`) : null;
    if (!row || (anchor! <= paragraphs[0]?.number && viewN <= paragraphs[0]?.number)) { el.scrollTop = 0; return; }
    el.scrollTop = row.getBoundingClientRect().top - el.getBoundingClientRect().top + el.scrollTop;
  }, [anchor, viewN, paragraphs, comments.length]);

  if (!signedIn) {
    return (
      <div className="panel" id="panel-list" ref={panel}>
        <p className="signin-hint">
          Kommentare und Protokoll gehören zu deinem Philo-Konto.<br />
          <ClaudeLoginButton compact returnPath={props.loginReturn} /> – Philo schickt dir dort einen Anmeldelink.
        </p>
      </div>
    );
  }

  const card = (c: Comment, n: number | null) => {
    const key = `${c.id}:${n ?? ""}`;
    const range = c.from_paragraph_number != null && c.to_paragraph_number != null && c.from_paragraph_number !== c.to_paragraph_number
      ? rangeLabel(c.from_paragraph_number, c.to_paragraph_number) : null;
    return (
      <div key={key} className={"card" + (props.openId === c.id ? " is-open" : "") + (props.expandedId === c.id ? " is-expanded" : "")}
           tabIndex={0} aria-expanded={props.expandedId !== undefined ? props.expandedId === c.id : undefined}
           onClick={(e) => { if (!(e.target as HTMLElement).closest("button, input")) props.onOpen(c); }}
           onKeyDown={(e) => { if (e.key === "Enter" && e.target === e.currentTarget) props.onOpen(c); }}>
        {props.renaming === key ? (
          <input className="rename" defaultValue={c.title ?? ""} aria-label="Neuer Titel" autoFocus
                 onFocus={(e) => e.currentTarget.select()}
                 onKeyDown={(e) => {
                   if (e.key === "Enter") props.onRenameDone(c, e.currentTarget.value);
                   if (e.key === "Escape") { e.stopPropagation(); props.onRenameDone(c, null); }
                 }}
                 onBlur={(e) => props.onRenameDone(c, e.currentTarget.value, true)} />
        ) : <div className="card-title">{c.title || "Ohne Titel"}</div>}
        <Markdown className="card-text" text={c.content ?? ""} />
        <div className="card-meta">
          <span>{fmtDate(c.updated_at)}</span>
          {range && <span className="also">{range}</span>}
          {c.anchor_status === "lost" && (
            <span className="tag lost" title="Der Absatz wurde neu geschnitten und nicht wiedergefunden.">Absatzbezug prüfen</span>
          )}
        </div>
        {props.confirmDelete === key && (
          <div className="confirm">
            Wirklich löschen?
            <button className="btn danger" onClick={() => props.onDelete(c, true)}>Löschen</button>
            <button className="btn" autoFocus onClick={() => props.onDelete(c, false)}>Abbrechen</button>
          </div>
        )}
        <button className="icon-btn hamb" aria-haspopup="menu" aria-label={`Menü zu „${c.title ?? ""}“`}
                onClick={(e) => { e.stopPropagation(); props.onCardMenu(e, c, key); }}>
          <Hamburger />
        </button>
      </div>
    );
  };

  return (
    <div className="panel" id="panel-list" ref={panel}>
      {whole.length > 0 && (
        <>
          <div className="group-label">{props.wholeLabel}</div>
          {whole.map((c) => card(c, null))}
          {withComments.length > 0 && <div className="group-label">Absätze</div>}
        </>
      )}
      {comments.length === 0 && <div className="empty">{props.emptyText ?? "Noch keine Kommentare. Rechtsklick auf einen Absatz oder ⋯ oben rechts."}</div>}
      {withComments.map((p) => (
        <div key={p.id}>
          <button className={"p-row" + (p.number === anchor ? " in-view" : "") + (p.number === currentN ? " is-current" : "")}
                  data-n={p.number} title={`Zu Absatz ${p.number}`} onClick={() => props.onJump(p.number)}>
            <span className="n">{p.number}|</span><span className="w">{firstWords(p.html)}</span>
          </button>
          {comments.filter((c) => commentCovers(c, p.number)).map((c) => card(c, p.number))}
        </div>
      ))}
    </div>
  );
}

// ---------------------------------------------------------------------------
// Comment editor (tab "Bearbeiten")
// ---------------------------------------------------------------------------

function ParaSelect({ id, label, paragraphs, min, value, onChange }: {
  id: string; label: string; paragraphs: Paragraph[]; min: number; value: number; onChange: (n: number) => void;
}) {
  return (
    <select id={id} aria-label={label} value={value} onChange={(e) => onChange(Number(e.target.value))}>
      {paragraphs.filter((p) => p.number >= min).map((p) => (
        <option key={p.id} value={p.number}>{p.number}| {firstWords(p.html)}</option>
      ))}
    </select>
  );
}

export function CommentEditor({ paragraphs, draft, dirty, saving, error, wholeLabel, targetN, onChange, onSave, onClose, onPhilo, onReload, toolbar = true }: {
  paragraphs: Paragraph[]; draft: Draft; dirty: boolean; saving: boolean; error: string | null; wholeLabel: string;
  targetN: number; onChange: (d: Draft) => void; onSave: () => void; onClose: () => void; onPhilo?: () => void;
  onReload: (() => void) | null;
  /** false: plain Markdown in the text field, no format buttons (reader inside Claude). */
  toolbar?: boolean;
}) {
  const last = paragraphs[paragraphs.length - 1]?.number ?? 0;
  const nextAfter = (n: number) => paragraphs.find((p) => p.number > n)?.number ?? n;
  const set = (patch: Partial<Draft>) => onChange({ ...draft, ...patch });

  let range;
  if (draft.from == null || draft.to == null) {
    range = (
      <>
        <label>Absatz</label>
        <div className="range-none">
          <span className="context">{wholeLabel}</span>
          <button className="btn" onClick={() => set({ from: targetN, to: targetN, anchorStatus: "ok" })}>Absatz zuordnen</button>
        </div>
      </>
    );
  } else if (draft.from === draft.to) {
    range = (
      <div className="range"><div className="range-follow">
        <ParaSelect id="rgFrom" label="Absatz" paragraphs={paragraphs} min={0} value={draft.from}
                    onChange={(v) => set({ from: v, to: v, anchorStatus: "ok" })} />
        <button className="pm" title="Bis Absatz hinzufügen" aria-label="Bis Absatz hinzufügen" disabled={draft.from >= last}
                onClick={() => set({ to: nextAfter(draft.from!), anchorStatus: "ok" })}>+</button>
      </div></div>
    );
  } else {
    range = (
      <div className="range">
        <ParaSelect id="rgFrom" label="Von Absatz" paragraphs={paragraphs} min={0} value={draft.from}
                    onChange={(v) => set({ from: v, to: Math.max(v, draft.to!), anchorStatus: "ok" })} />
        <div className="range-follow">
          <span className="range-to">bis</span>
          <ParaSelect id="rgTo" label="Bis Absatz" paragraphs={paragraphs} min={draft.from} value={draft.to}
                      onChange={(v) => set({ to: Math.max(v, draft.from!), anchorStatus: "ok" })} />
          <button className="pm" title="Nur ein Absatz" aria-label="Bis Absatz entfernen"
                  onClick={() => set({ to: draft.from, anchorStatus: "ok" })}>−</button>
        </div>
      </div>
    );
  }

  return (
    <div className="editor">
      <input type="text" aria-label="Titel" placeholder="Titel" value={draft.title}
             onChange={(e) => set({ title: e.target.value })} />
      {range}
      {toolbar && <markdown-toolbar for="edText" aria-label="Markdown">
        <md-bold><button type="button" aria-label="Fett"><strong>B</strong></button></md-bold>
        <md-italic><button type="button" aria-label="Kursiv"><em>I</em></button></md-italic>
        <md-quote><button type="button" aria-label="Zitat">„</button></md-quote>
        <md-unordered-list><button type="button" aria-label="Liste">•</button></md-unordered-list>
        <md-link><button type="button" aria-label="Link">↗</button></md-link>
      </markdown-toolbar>}
      <textarea id="edText" aria-label="Text" value={draft.content}
                onChange={(e) => set({ content: e.target.value })}
                onInput={(e) => set({ content: (e.target as HTMLTextAreaElement).value })} />
      {error && (
        <p className="error">
          {error} {onReload && <button className="btn" onClick={onReload}>Neu laden</button>}
        </p>
      )}
      <div className="actions">
        {onPhilo && <button className="btn" disabled={dirty || !draft.id} title={dirty ? "Erst speichern" : undefined} onClick={onPhilo}>✦ Mit Philo</button>}
        <span style={{ flex: 1 }} />
        <button className="btn" onClick={onClose}>Schließen</button>
        <button className="btn primary" disabled={!dirty || saving} onClick={onSave}>{saving ? "Speichere …" : "Speichern"}</button>
      </div>
    </div>
  );
}

// ---------------------------------------------------------------------------
// Protocol (tab "Bearbeiten")
// ---------------------------------------------------------------------------

export function ProtocolPanel({ entries, citation, paragraphs, onAppend, onClose, onJump }: {
  entries: ProtocolEntry[] | null; citation: string; paragraphs: Paragraph[];
  /** Without onAppend the protocol is read-only (reader inside Claude: Philo appends). */
  onAppend?: (text: string) => Promise<boolean>; onClose: () => void; onJump: (n: number) => void;
}) {
  const [text, setText] = useState("");
  const [busy, setBusy] = useState(false);
  const words = (n: number) => firstWords(paragraphs.find((p) => p.number === n)?.html ?? "");
  return (
    <div className="editor">
      <div className="context">Protokoll · {citation}</div>
      {entries == null && <div className="empty">Lade …</div>}
      {entries?.length === 0 && <div className="empty">Noch keine Einträge.</div>}
      {entries?.map((e) => (
        <div className="proto-entry" key={e.entry_id}>
          <div className="d">{fmtDate(e.created_at, true)}</div>
          <Markdown className="t" text={e.content ?? ""} />
          {e.from_paragraph_number != null && (
            <span className="ref" onClick={() => onJump(e.from_paragraph_number!)}>
              {e.from_paragraph_number}| · {words(e.from_paragraph_number)}
            </span>
          )}
        </div>
      ))}
      {onAppend && (
        <>
          <label htmlFor="protoNew">Eintrag anhängen</label>
          <textarea id="protoNew" style={{ minHeight: "6rem" }} placeholder="Notiz zum Vortrag …" value={text}
                    onChange={(e) => setText(e.target.value)} />
        </>
      )}
      <div className="actions">
        <button className="btn" onClick={onClose}>Schließen</button>
        {onAppend && (
          <button className="btn primary" disabled={!text.trim() || busy}
                  onClick={async () => { setBusy(true); if (await onAppend(text.trim())) setText(""); setBusy(false); }}>
            Anhängen
          </button>
        )}
      </div>
    </div>
  );
}
