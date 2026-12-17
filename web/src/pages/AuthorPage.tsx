import { useEffect } from "react";
import { Link, useLocation, useParams } from "react-router-dom";
import { api } from "../lib/api";
import { readHref } from "../lib/format";
import { usePageClass, useTitle } from "../lib/usePageClass";
import type { LectureItem } from "../lib/types";
import CatalogHeader from "./CatalogHeader";
import { useLoad } from "./useLoad";

function LectureLink({ l, current }: { l: LectureItem; current?: string | null }) {
  return (
    <li>
      <Link className={l.source_id === current ? "is-current" : ""} to={readHref(l.source_id, l.segment_index)}>
        {l.title} <span className="child-meta">{[l.place, l.date_display].filter(Boolean).join(", ")}</span>
      </Link>
    </li>
  );
}

export default function AuthorPage() {
  usePageClass("page-author");
  const { slug = "" } = useParams();
  const { state, hash } = useLocation() as { state: { from?: string; series?: string } | null; hash: string };
  const { data, error } = useLoad(() => api.author(slug), [slug]);
  useTitle(data?.name);
  useEffect(() => {
    if (data && hash) document.getElementById(hash.slice(1))?.scrollIntoView();
  }, [data, hash]);
  const span = (a: number | null, b: number | null) => (a && b && a !== b ? `${a}–${b}` : a ? String(a) : "");

  return (
    <>
      <CatalogHeader><span className="book-header-sep">·</span><span>{data?.name ?? ""}</span></CatalogHeader>
      <main className="catalog">
        {error && <p className="error-box">{error}</p>}
        {!data && !error && <p className="loading">Lade …</p>}
        {data && (
          <>
            <h1>{data.name}</h1>
            <p className="catalog-lead">Werke, Vortragsreihen und Einzelvorträge im Korpus.</p>
            <div className="work-list">
              {data.works.map((w) => (
                <details className="work" key={w.id} open={state?.series === w.id}>
                  <summary className="work-summary">
                    <span className="work-title">{w.title}</span>
                    <span className="work-meta">{[w.year, `${w.chapters.length} Kapitel`].filter(Boolean).join(" · ")}</span>
                  </summary>
                  <ul className="work-children">
                    {w.chapters.map((c) => (
                      <li key={c.segment_index}><Link to={readHref(w.source_id, c.segment_index)}>{c.title}</Link></li>
                    ))}
                  </ul>
                </details>
              ))}
              {data.series.map((s) => (
                <details className="work" key={s.id} open={state?.series === s.id}>
                  <summary className="work-summary">
                    <span className="work-title">{s.title}</span>
                    <span className="work-meta">{[span(s.year_from, s.year_to), s.places.join(", "), `${s.lectures.length} Vorträge`].filter(Boolean).join(" · ")}</span>
                  </summary>
                  <ul className="work-children">
                    {s.lectures.map((l) => <LectureLink key={l.source_id} l={l} current={state?.from} />)}
                  </ul>
                </details>
              ))}
            </div>
            {data.single_lectures.length > 0 && (
              <>
                <h2 id="einzelvortraege">Einzelvorträge</h2>
                <ul className="work-children" style={{ marginLeft: 0 }}>
                  {data.single_lectures.map((l) => <LectureLink key={l.source_id} l={l} current={state?.from} />)}
                </ul>
              </>
            )}
          </>
        )}
      </main>
    </>
  );
}
