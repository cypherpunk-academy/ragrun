import { Link } from "react-router-dom";
import type { Chapter } from "../lib/types";
import { readHref } from "../lib/format";
import { Bubble, Dots } from "./icons";

type Props = {
  chapter: Chapter;
  count: number;
  sidebarOpen: boolean;
  onToggleSidebar: () => void;
  menuOpen: boolean;
  onMenu: (x: number, y: number) => void;
};

/** K2: fixed two-line header (author · place, date · title / Reihe: … or Buch: …). */
export default function ReaderHeader({ chapter, count, sidebarOpen, onToggleSidebar, menuOpen, onMenu }: Props) {
  const { header, author, prev, next } = chapter;
  const second = header.second_line;
  const parts = [...header.leading, ...header.tail];
  const authorState = { from: chapter.source_id, series: second?.series_id };

  return (
    <header className="book-header" id="header">
      <button className="icon-btn" aria-expanded={sidebarOpen} title="Kommentare (Seitenleiste)" onClick={onToggleSidebar}>
        <Bubble />
        <span className="badge">{count}</span>
      </button>
      <div className="lecture-kicker">
        <div className="lecture-kicker-row">
          {prev ? (
            <Link className="book-header-arrow" to={readHref(prev.source_id, prev.segment_index)} title={`Zurück: ${prev.title ?? ""}`}>‹</Link>
          ) : <span className="book-header-arrow is-absent" aria-hidden="true">‹</span>}
          <div className="book-header-text">
            <p className="book-header-line">
              {parts.map((part, i) => {
                const isAuthor = i === 0 && author && part === author.name;
                const isTail = i >= header.leading.length;
                return (
                  <span key={i}>
                    {i > 0 && <span className="book-header-sep">·</span>}
                    {isAuthor ? (
                      <Link className="book-header-keep book-header-link book-header-author" to={`/autor/${author.slug}`} state={authorState}>{part}</Link>
                    ) : (
                      <span className={isTail ? "book-header-tail" : "book-header-keep"}>{part}</span>
                    )}
                  </span>
                );
              })}
            </p>
            {second && (
              <p className="book-header-secondary">
                <Link className="book-header-link" to={`/reihe/${encodeURIComponent(second.series_id)}`}
                      state={{ from: chapter.source_id, segment: chapter.segment_index }}>
                  <span className="book-header-secondary-prefix">{second.label}:</span>{" "}
                  <span className="book-header-secondary-title">{second.title}</span>
                </Link>
              </p>
            )}
          </div>
          {next ? (
            <Link className="book-header-arrow" to={readHref(next.source_id, next.segment_index)} title={`Weiter: ${next.title ?? ""}`}>›</Link>
          ) : <span className="book-header-arrow is-absent" aria-hidden="true">›</span>}
        </div>
      </div>
      <button className="icon-btn" aria-haspopup="menu" aria-expanded={menuOpen} title="Menü"
              onClick={(e) => {
                e.stopPropagation();
                const r = e.currentTarget.getBoundingClientRect();
                onMenu(r.right - 260, r.bottom + 6);
              }}>
        <Dots />
      </button>
    </header>
  );
}
