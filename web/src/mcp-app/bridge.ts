// Host bridge for the Philo reader as an MCP App. The reader holds no token:
// every data call goes through callServerTool with the connector's sign-in.
import { App, type McpUiHostContext } from "@modelcontextprotocol/ext-apps/app-with-deps";
import type { Chapter } from "../lib/types";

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
