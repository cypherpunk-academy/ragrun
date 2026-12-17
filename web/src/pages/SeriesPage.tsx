import { Link, useLocation, useParams } from "react-router-dom";
import { api } from "../lib/api";
import { readHref } from "../lib/format";
import { usePageClass, useTitle } from "../lib/usePageClass";
import CatalogHeader from "./CatalogHeader";
import { useLoad } from "./useLoad";

export default function SeriesPage() {
  usePageClass("page-series");
  const { id = "" } = useParams();
  const { state } = useLocation() as { state: { from?: string; segment?: number } | null };
  const { data, error } = useLoad(() => api.series(id), [id]);
  useTitle(data?.title);

  return (
    <>
      <CatalogHeader>
        {data && (
          <>
            <span className="book-header-sep">·</span>
            <Link className="book-header-link" to={`/autor/${data.author.slug}`} state={{ series: data.id, from: state?.from }}>
              {data.author.name}
            </Link>
          </>
        )}
      </CatalogHeader>
      <main className="catalog">
        {error && <p className="error-box">{error}</p>}
        {!data && !error && <p className="loading">Lade …</p>}
        {data?.kind === "series" && (
          <>
            <h1>{data.title}</h1>
            <p className="catalog-lead">
              {[data.year_from === data.year_to ? data.year_from : `${data.year_from}–${data.year_to}`, data.places.join(", "), `${data.lectures.length} Vorträge`].filter(Boolean).join(" · ")}
            </p>
            <ul className="lecture-list">
              {data.lectures.map((l) => (
                <li key={l.source_id}>
                  <Link className={l.source_id === state?.from ? "is-current" : ""} to={readHref(l.source_id, l.segment_index)}>
                    <span className="lecture-num">{l.title}</span>
                    <span className="lecture-meta">{[l.date_display, l.place].filter(Boolean).join(", ")}</span>
                  </Link>
                </li>
              ))}
            </ul>
          </>
        )}
        {data?.kind === "book" && (
          <>
            <h1>{data.title}</h1>
            <p className="catalog-lead">{[data.year, `${data.chapters.length} Kapitel`].filter(Boolean).join(" · ")}</p>
            <ul className="lecture-list">
              {data.chapters.map((c, i) => (
                <li key={c.segment_index}>
                  <Link className={c.segment_index === state?.segment ? "is-current" : ""} to={readHref(data.id, c.segment_index)}>
                    <span className="lecture-num">{i + 1}</span>
                    <span>{c.title}</span>
                  </Link>
                </li>
              ))}
            </ul>
          </>
        )}
      </main>
    </>
  );
}
