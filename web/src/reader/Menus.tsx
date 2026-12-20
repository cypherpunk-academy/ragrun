import { useLayoutEffect, useRef, useState, type KeyboardEvent, type ReactNode } from "react";
import {
  getClient, getSize, getTheme, setClient, setSize, setTheme,
  type PhiloClient, type Size, type Theme,
} from "../lib/settings";

type Pos = { x: number; y: number };

/** Positioned popup menu: kept inside the viewport, first item focused, arrow keys move. */
function Popup({ pos, label, children }: { pos: Pos; label: string; children: ReactNode }) {
  const ref = useRef<HTMLDivElement>(null);
  const [place, setPlace] = useState<Pos>(pos);
  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    const w = el.offsetWidth, h = el.offsetHeight;
    setPlace({
      x: Math.max(8, Math.min(pos.x, window.innerWidth - w - 8)),
      y: Math.max(8, Math.min(pos.y, window.innerHeight - h - 8)),
    });
    (el.querySelector(".menu-item") as HTMLElement | null)?.focus();
  }, [pos.x, pos.y]);
  function keys(e: KeyboardEvent<HTMLDivElement>) {
    if (e.key !== "ArrowDown" && e.key !== "ArrowUp") return;
    e.preventDefault();
    const items = Array.from(e.currentTarget.querySelectorAll<HTMLElement>(".menu-item, [role=radio]"));
    const i = items.indexOf(document.activeElement as HTMLElement);
    const step = e.key === "ArrowDown" ? 1 : items.length - 1;
    items[(i + step) % items.length]?.focus();
  }
  return (
    <div ref={ref} className="menu" role="menu" aria-label={label} style={{ left: place.x, top: place.y }}
         onClick={(e) => e.stopPropagation()} onKeyDown={keys}>
      {children}
    </div>
  );
}

export function Item({ icon, label, onClick, danger }: { icon: string; label: string; onClick: () => void; danger?: boolean }) {
  return (
    <button className={"menu-item" + (danger ? " danger" : "")} role="menuitem" onClick={onClick}>
      <span className="ico">{icon}</span>{label}
    </button>
  );
}

function Seg<T extends string>({ label, value, options, onChange }: {
  label: string; value: T; options: [T, string][]; onChange: (v: T) => void;
}) {
  return (
    <div className="menu-row">
      <span>{label}</span>
      <span className="seg" role="radiogroup" aria-label={label}>
        {options.map(([v, text]) => (
          <button key={v} role="radio" aria-checked={value === v} onClick={() => onChange(v)}>{text}</button>
        ))}
      </span>
    </div>
  );
}

/** K5: context menu for the current paragraph or a text selection.
 *  `settings="app"` (reader inside Claude): only the font size; the host sets the theme
 *  and there is no Philo client to choose. */
export function ContextMenu({ pos, head, selection, onAsk, onComment, onProtocol, settings = "web" }: {
  pos: Pos; head: ReactNode; selection: boolean;
  onAsk?: () => void; onComment?: () => void; onProtocol?: () => void;
  settings?: "web" | "app";
}) {
  const web = settings === "web";
  const [theme, setT] = useState<Theme>(getTheme());
  const [size, setS] = useState<Size>(getSize());
  const [client, setC] = useState<PhiloClient>(() => (web ? getClient() : "claude"));
  return (
    <Popup pos={pos} label="Kontextmenü">
      <div className="menu-head">{head}</div>
      {onAsk && <Item icon="✦" label="Philo fragen" onClick={onAsk} />}
      {onComment && <Item icon="✎" label={selection ? "Kommentar zur Auswahl" : "Kommentar anlegen"} onClick={onComment} />}
      {onProtocol && <Item icon="☰" label="Protokoll" onClick={onProtocol} />}
      {(onAsk || onComment || onProtocol) && <div className="menu-sep" />}
      <div className="menu-label">Einstellungen</div>
      {web && (
        <Seg label="Darstellung" value={theme} options={[["default", "Hell"], ["dark", "Dunkel"]]}
             onChange={(v) => { setTheme(v); setT(v); }} />
      )}
      <Seg label="Schrift" value={size} options={[["base", "A"], ["l", "A+"], ["xl", "A++"]]}
           onChange={(v) => { setSize(v); setS(v); }} />
      {web && (
        <Seg label="Philo-Client" value={client} options={[["claude", "claude.ai"], ["copy", "Kopieren"]]}
             onChange={(v) => { setClient(v); setC(v); }} />
      )}
    </Popup>
  );
}

/** K6 card menu (hamburger). */
export function CardMenu({ pos, title, onEdit, onRename, onPhilo, onDelete }: {
  pos: Pos; title: string; onEdit?: () => void; onRename: () => void; onPhilo?: () => void; onDelete: () => void;
}) {
  return (
    <Popup pos={pos} label="Kommentar-Menü">
      <div className="menu-head">{title}</div>
      {onEdit && <Item icon="¶" label="Text bearbeiten" onClick={onEdit} />}
      <Item icon="✎" label="Kommentar umbenennen" onClick={onRename} />
      {onPhilo && <Item icon="✦" label="Mit Philo bearbeiten" onClick={onPhilo} />}
      <div className="menu-sep" />
      <Item icon="🗑" label="Löschen" onClick={onDelete} danger />
    </Popup>
  );
}
