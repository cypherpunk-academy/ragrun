import { accessToken, saveSession, type WebSession } from "./auth";
import type { Chapter, Comment, Corpus, Author, ProtocolEntry, SeriesPageData } from "./types";

const BASE = ((import.meta.env.VITE_API_BASE as string | undefined) || "").replace(/\/$/, "");

export class ApiError extends Error {
  constructor(public status: number, public code: string, message: string, public detail: Record<string, unknown> = {}) {
    super(message);
  }
}

async function call<T>(method: string, path: string, body?: unknown, auth = false): Promise<T> {
  const headers: Record<string, string> = {};
  if (body !== undefined) headers["Content-Type"] = "application/json";
  if (auth) {
    const token = await accessToken();
    if (!token) throw new ApiError(401, "signed_out", "Nicht angemeldet");
    headers.Authorization = `Bearer ${token}`;
  }
  const res = await fetch(`${BASE}/web${path}`, {
    method,
    headers,
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  if (res.status === 401 && auth) saveSession(null); // session ended on the server
  if (res.status === 204) return undefined as T;
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const d = (data && typeof data.detail === "object" && data.detail) || {};
    throw new ApiError(res.status, String(d.code || res.status), String(d.error || data.detail || res.statusText), d);
  }
  return data as T;
}

const q = (params: Record<string, string | number | undefined | null>) =>
  "?" + Object.entries(params)
    .filter(([, v]) => v !== undefined && v !== null && v !== "")
    .map(([k, v]) => `${k}=${encodeURIComponent(String(v))}`)
    .join("&");

export type LoginResult = WebSession & { return_path: string | null };

/** Public catalog data from elsewhere (the reader inside Claude asks the MCP server). */
type CatalogSource = { author: (slug: string) => Promise<Author>; series: (id: string) => Promise<SeriesPageData> };
let catalogSource: CatalogSource | null = null;
export const setCatalogSource = (s: CatalogSource | null) => { catalogSource = s; };

export const api = {
  loginExchange: (code: string) => call<LoginResult>("POST", "/login/exchange", { code }),
  logout: () => call<void>("POST", "/logout", undefined, true),
  chapter: (sourceId: string, segment?: string) => call<Chapter>("GET", "/chapter" + q({ source_id: sourceId, segment })),
  chapterOfParagraph: (paragraphId: string) => call<Chapter>("GET", "/chapter" + q({ paragraph_id: paragraphId })),
  corpus: () => call<Corpus>("GET", "/corpus"),
  author: (slug: string) => catalogSource?.author(slug) ?? call<Author>("GET", `/authors/${encodeURIComponent(slug)}`),
  series: (id: string) => catalogSource?.series(id) ?? call<SeriesPageData>("GET", `/series/${encodeURIComponent(id)}`),

  comments: (sourceId: string, segment: number) =>
    call<{ comments: Comment[] }>("GET", "/comments" + q({ source_id: sourceId, segment, kind: "comment" }), undefined, true),
  createComment: (body: Record<string, unknown>) => call<Comment>("POST", "/comments", body, true),
  updateComment: (id: string, body: Record<string, unknown>) => call<Comment>("PATCH", `/comments/${id}`, body, true),
  deleteComment: (id: string) => call<void>("DELETE", `/comments/${id}`, undefined, true),

  protocol: (sourceId: string, segment: number) =>
    call<{ entries: ProtocolEntry[] }>("GET", "/protocol" + q({ source_id: sourceId, segment }), undefined, true),
  appendProtocol: (body: Record<string, unknown>) => call<{ entry_id: string }>("POST", "/protocol", body, true),

  createHandoff: (body: Record<string, unknown>) => call<{ id: string }>("POST", "/handoffs", body, true),
};
