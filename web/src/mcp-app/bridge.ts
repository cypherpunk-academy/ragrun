// Host bridge for the Philo reader as an MCP App. The reader holds no token:
// every data call goes through callServerTool with the connector's sign-in.
import { App, type McpUiHostContext } from "@modelcontextprotocol/ext-apps/app-with-deps";
import type { Author, Chapter, Comment, ProtocolEntry, SeriesPageData } from "../lib/types";

export type ReaderChapter = Chapter & { web_url?: string };

/** structuredContent of open_reader (app/mcp_server/reader_app.py). */
export type OpenResult = {
  paragraph_id: string;
  source_id: string;
  segment_index: number | null;
  paragraph_number: number | null;
  zitierform: string;
  return_url: string;
  web_path: string;
  web_url: string;
  text: string;
  /** open_reader(refs=…): the answer's sources [1], [2], … */
  refs?: SourceRef[];
};

export type SourceRef = {
  n: number;
  paragraph_id: string;
  source_id: string;
  segment_index: number | null;
  paragraph_number: number | null;
  zitierform: string;
  return_url: string;
};

export const app = new App(
  { name: "philo-reader", version: "0.1.0" },
  { tools: { listChanged: true }, availableDisplayModes: ["inline", "fullscreen"] },
  { autoResize: true },
);

type ToolResult = Awaited<ReturnType<App["callServerTool"]>>;

/** JSON payload of a tool result: structuredContent, else the first text block. */
export function payloadOf<T>(res: ToolResult): T | null {
  if (res.structuredContent) return res.structuredContent as T;
  const block = res.content?.find((c) => c.type === "text") as { text?: string } | undefined;
  if (!block?.text) return null;
  try { return JSON.parse(block.text) as T; } catch { return null; }
}

export async function fetchChapter(
  args: { paragraph_id: string } | { source_id: string; segment: string },
): Promise<ReaderChapter> {
  const res = await app.callServerTool({ name: "get_chapter", arguments: args });
  const data = payloadOf<ReaderChapter & { error?: string }>(res);
  if (res.isError || !data || data.error) throw new Error(data?.error || "Kapitel nicht verfügbar");
  return data;
}

/** One-time sign-in link for the web reader; never shown, logged or sent to the chat. */
export async function webLoginUrl(returnPath: string): Promise<string | null> {
  const res = await app.callServerTool({ name: "web_login", arguments: { return_path: returnPath } });
  const data = payloadOf<{ url?: string }>(res);
  return !res.isError && data?.url ? data.url : null;
}

export type HostContext = McpUiHostContext;

// ---- comments and protocol (app-only server tools, same shapes as the web API) ----

export class ToolError extends Error {
  constructor(message: string, readonly code: string) { super(message); }
}

async function call<T>(name: string, args: Record<string, unknown>): Promise<T> {
  const res = await app.callServerTool({ name, arguments: args });
  const data = payloadOf<T & { error?: string; code?: string }>(res);
  if (res.isError || !data) throw new ToolError("Philo ist gerade nicht erreichbar.", "tool_error");
  if (data.error) throw new ToolError(data.error, data.code ?? "error");
  return data;
}

export const notes = {
  comments: (sourceId: string, segment: number) =>
    call<{ comments: Comment[] }>("reader_comments", { source_id: sourceId, segment: String(segment) }),
  save: (args: Record<string, unknown>) => call<Comment>("reader_save_comment", args),
  remove: (id: string) => call<{ ok: boolean }>("reader_delete_comment", { comment_id: id }),
  protocol: (sourceId: string, segment: number, append?: string, fromParagraphId?: string | null) =>
    call<{ entries: ProtocolEntry[] }>("reader_protocol", {
      source_id: sourceId, segment: String(segment),
      ...(append ? { append, from_paragraph_id: fromParagraphId ?? null } : {}),
    }),
};

// ---- public catalog pages (author, series) through the MCP server ----
export const catalog = {
  author: (slug: string) => call<Author>("reader_author", { slug }),
  series: (id: string) => call<SeriesPageData>("reader_series", { series_id: id }),
};
