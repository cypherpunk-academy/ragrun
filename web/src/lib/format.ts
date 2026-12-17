export function firstWords(html: string, k = 4): string {
  const text = html.replace(/<[^>]+>/g, "").replace(/­/g, "").replace(/&[a-z#0-9]+;/gi, " ");
  return text.split(/\s+/).filter(Boolean).slice(0, k).join(" ") + " …";
}

export function fmtDate(iso: string, withTime = false): string {
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  const date = d.toLocaleDateString("de-DE", { day: "2-digit", month: "2-digit", year: "numeric" });
  return withTime ? `${date} ${d.toLocaleTimeString("de-DE", { hour: "2-digit", minute: "2-digit" })}` : date;
}

export const rangeLabel = (from: number, to: number) => (from === to ? `${from}|` : `${from}|–${to}|`);

/** The citation line used in Philo prompts. */
export function citationOf(ch: {
  source_type: string; source_title: string | null; segment_title: string | null;
  lecture: { title: string | null; place: string | null; date_display: string | null; series: string | null } | null;
}): string {
  if (ch.source_type === "lecture" && ch.lecture) {
    const l = ch.lecture;
    return [l.series, l.title, l.place, l.date_display].filter(Boolean).join(", ");
  }
  return [ch.source_title, ch.segment_title].filter(Boolean).join(", ");
}

/** Route for a chapter/lecture. */
export const readHref = (sourceId: string, segmentIndex?: number | null, paragraphId?: string) =>
  `/lesen/${sourceId}${segmentIndex != null ? `/${segmentIndex}` : ""}${paragraphId ? `#${paragraphId}` : ""}`;
