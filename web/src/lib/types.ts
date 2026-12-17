export type Paragraph = { id: string; number: number; html: string };

export type NavEntry = {
  source_id: string;
  segment_index: number;
  first_paragraph_id: string;
  title: string | null;
} | null;

export type Chapter = {
  source_id: string;
  segment_index: number;
  segment_slug: string | null;
  segment_title: string | null;
  source_type: string;
  source_title: string | null;
  author: { name: string; slug: string } | null;
  lecture: {
    title: string | null;
    place: string | null;
    date: string | null;
    date_display: string | null;
    series: string | null;
    ga: string | null;
  } | null;
  header: {
    leading: string[];
    tail: string[];
    second_line: { label: string; title: string; series_id: string } | null;
  };
  prev: NavEntry;
  next: NavEntry;
  paragraphs: Paragraph[];
};

export type Comment = {
  id: string;
  kind: string;
  title: string | null;
  content: string;
  status: string;
  version: number;
  source_id: string | null;
  segment_index: number | null;
  from_paragraph_id: string | null;
  to_paragraph_id: string | null;
  from_paragraph_number: number | null;
  to_paragraph_number: number | null;
  anchor_status: string;
  created_at: string;
  updated_at: string;
};

export type ProtocolEntry = {
  entry_id: string;
  entry_type: string;
  content: string;
  created_at: string;
  from_paragraph_id: string | null;
  from_paragraph_number: number | null;
  to_paragraph_number: number | null;
};

export type LectureItem = {
  source_id: string;
  segment_index: number;
  first_paragraph_id: string;
  title: string | null;
  date: string | null;
  date_display: string | null;
  place: string | null;
  ga: string | null;
};

export type ChapterItem = {
  segment_index: number;
  segment_slug: string | null;
  title: string | null;
  first_paragraph_id: string;
};

export type Work = {
  id: string;
  source_id: string;
  title: string | null;
  year: number | null;
  ga: string | null;
  chapters: ChapterItem[];
};

export type Series = {
  id: string;
  title: string;
  year_from: number | null;
  year_to: number | null;
  places: string[];
  lectures: LectureItem[];
};

export type Author = {
  slug: string;
  name: string;
  works: Work[];
  series: Series[];
  single_lectures: LectureItem[];
};

export type AuthorSummary = {
  slug: string;
  name: string;
  works: { id: string; title: string | null; year: number | null; n_chapters: number }[];
  series: { id: string; title: string; year_from: number | null; year_to: number | null; n_lectures: number }[];
  n_single_lectures: number;
  n_lectures: number;
};

export type Corpus = { primary: AuthorSummary[]; secondary: AuthorSummary[] };

export type SeriesPageData =
  | { kind: "book"; id: string; title: string; year: number | null; ga: string | null;
      author: { slug: string; name: string }; chapters: ChapterItem[] }
  | { kind: "series"; id: string; title: string; year_from: number | null; year_to: number | null;
      places: string[]; author: { slug: string; name: string }; lectures: LectureItem[] };
