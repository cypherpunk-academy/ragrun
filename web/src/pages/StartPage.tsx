import { Link } from "react-router-dom";
import { api } from "../lib/api";
import { usePageClass, useTitle } from "../lib/usePageClass";
import type { AuthorSummary } from "../lib/types";
import CatalogHeader from "./CatalogHeader";
import { useLoad } from "./useLoad";

const span = (a: number | null, b: number | null) => (a && b && a !== b ? `${a}–${b}` : a ? String(a) : "");

function AuthorBlock({ a }: { a: AuthorSummary }) {
  return (
    <section>
      <h2><Link className="work-title" to={`/autor/${a.slug}`}>{a.name}</Link></h2>
      <div className="work-list">
        {a.works.map((w) => (
          <div className="work work-single" key={w.id}>
            <Link className="work-title" to={`/reihe/${w.id}`}>{w.title}</Link>{" "}
            <span className="work-meta">{[w.year, `${w.n_chapters} Kapitel`].filter(Boolean).join(" · ")}</span>
          </div>
        ))}
        {a.series.map((s) => (
          <div className="work work-single" key={s.id}>
            <Link className="work-title" to={`/reihe/${s.id}`}>{s.title}</Link>{" "}
            <span className="work-meta">{[span(s.year_from, s.year_to), `${s.n_lectures} Vorträge`].filter(Boolean).join(" · ")}</span>
          </div>
        ))}
        {a.n_single_lectures > 0 && (
          <div className="work work-single">
            <Link className="work-title" to={`/autor/${a.slug}#einzelvortraege`}>Einzelvorträge</Link>{" "}
            <span className="work-meta">{a.n_single_lectures} Vorträge</span>
          </div>
        )}
      </div>
    </section>
  );
}

export default function StartPage() {
  usePageClass("page-start");
  const { data, error } = useLoad(() => api.corpus(), []);
  useTitle("Philo-Korpus");
  return (
    <>
      <CatalogHeader />
      <main className="catalog">
        <h1>Philo-Korpus</h1>
        <p className="catalog-lead">Werke und Vorträge, die Philo von Freisinn lesen kann.</p>
        {error && <p className="error-box">{error}</p>}
        {!data && !error && <p className="loading">Lade …</p>}
        {data?.primary.map((a) => <AuthorBlock key={a.slug} a={a} />)}
        {data && data.secondary.length > 0 && (
          <>
            <h2 style={{ marginTop: "3rem" }}>Sekundärliteratur</h2>
            {data.secondary.map((a) => <AuthorBlock key={a.slug} a={a} />)}
          </>
        )}
      </main>
    </>
  );
}
