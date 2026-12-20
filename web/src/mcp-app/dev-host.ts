// Local test host for the MCP App reader (npm run dev, then /src/mcp-app/dev-host.html).
// Mimics Claude's bridge: get_chapter comes from the local web API, web_login is faked.
import { AppBridge, PostMessageTransport } from "@modelcontextprotocol/ext-apps/app-bridge";
import builtUrl from "../../../app/mcp_server/ui/reader.html?url";
import type { McpUiHostContext } from "@modelcontextprotocol/ext-apps/app-with-deps";

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const frame = $<HTMLIFrameElement>("frame");
const log = (...a: unknown[]) => { $("log").textContent = `${a.map((x) => typeof x === "string" ? x : JSON.stringify(x)).join(" ")}\n` + $("log").textContent; };
$<HTMLInputElement>("pid").value = new URLSearchParams(location.search).get("pid") ?? "";

const text = (t: string) => ({ content: [{ type: "text" as const, text: t }] });
let bridge: AppBridge | null = null;
let ctx: McpUiHostContext = {};

function context(mode: "inline" | "fullscreen"): McpUiHostContext {
  const width = Number($<HTMLSelectElement>("width").value);
  const full = $<HTMLInputElement>("full").checked;
  const height = Math.min(window.innerHeight - 140, 760);
  frame.style.width = `${width}px`;
  frame.style.height = mode === "fullscreen" ? `${height}px` : frame.style.height || "300px";
  return {
    theme: $<HTMLSelectElement>("theme").value as "light" | "dark",
    displayMode: mode,
    availableDisplayModes: full ? ["inline", "fullscreen"] : ["inline"],
    containerDimensions: mode === "fullscreen" ? { width, height } : { width, maxHeight: 420 },
    safeAreaInsets: mode === "fullscreen" ? { top: 0, right: 0, bottom: 24, left: 0 } : { top: 0, right: 0, bottom: 0, left: 0 },
  };
}

function setMode(mode: "inline" | "fullscreen") {
  ctx = context(mode);
  bridge?.setHostContext(ctx);
}

async function chapter(args: Record<string, unknown>) {
  const q = new URLSearchParams(Object.entries(args).filter(([, v]) => v != null).map(([k, v]) => [k, String(v)]));
  const r = await fetch(`/web/chapter?${q}`);
  return r.ok ? { ...(await r.json()), web_url: `http://localhost:5173/lesen/x` } : { error: "chapter not found" };
}

// In-memory comments and protocol (same shapes as the server's reader_* tools).
type Fake = Record<string, unknown> & { id: string; version: number };
// One comment with Markdown on paragraph 5 (dev only) so the list has something to show.
const fake = { comments: [{ id: "c-demo", version: 1, kind: "comment", title: "Sonne und Venus",
  content: "**Empirismus** folgt auf *Mystik*:\n\n- Venus → Sonne\n- Idealismus → Rationalismus\n\n> Die Seele ändert ihre Weltanschauung.\n\n[Link](https://example.com) <script>alert(1)</script>",
  from_paragraph_number: 5, to_paragraph_number: 5, anchor_status: "ok", status: "draft",
  created_at: "2026-12-18T10:00:00Z", updated_at: "2026-12-18T10:00:00Z" }] as Fake[], protocol: [] as Record<string, unknown>[], chapter: null as null | { paragraphs: { id: string; number: number }[] } };
function fakeNotes(name: string, a: Record<string, unknown>) {
  const num = (id: unknown) => fake.chapter?.paragraphs.find((p) => p.id === id)?.number ?? null;
  const now = new Date().toISOString();
  if (name === "reader_comments") return { comments: fake.comments };
  if (name === "reader_delete_comment") { fake.comments = fake.comments.filter((c) => c.id !== a.comment_id); return { ok: true }; }
  if (name === "reader_protocol") {
    if (a.append) fake.protocol.push({ entry_id: crypto.randomUUID(), entry_type: "note", content: a.append, created_at: now,
      from_paragraph_id: a.from_paragraph_id ?? null, from_paragraph_number: num(a.from_paragraph_id), to_paragraph_number: num(a.from_paragraph_id) });
    return { entries: fake.protocol };
  }
  if (name === "reader_save_comment") {
    const range = (c: Fake) => {
      c.from_paragraph_id = a.from_paragraph_id ?? null; c.to_paragraph_id = a.to_paragraph_id ?? a.from_paragraph_id ?? null;
      c.from_paragraph_number = num(c.from_paragraph_id); c.to_paragraph_number = num(c.to_paragraph_id);
    };
    if (!a.comment_id) {
      const c: Fake = { id: crypto.randomUUID(), kind: "comment", title: a.title ?? null, content: a.content ?? "", status: "draft",
        version: 1, anchor_status: "ok", created_at: now, updated_at: now };
      range(c); fake.comments.push(c); return c;
    }
    const c = fake.comments.find((x) => x.id === a.comment_id);
    if (!c) return { error: "comment not found", code: "not_found" };
    if (c.version !== a.expected_version) return { error: "conflict", code: "conflict" };
    const f = (a.fields as string[]) ?? [];
    if (f.includes("title")) c.title = a.title; if (f.includes("content")) c.content = a.content;
    if (a.remove_paragraphs) { a.from_paragraph_id = null; range(c); } else if (f.includes("paragraphs")) range(c);
    c.version += 1; c.updated_at = now; return c;
  }
  return { error: "unknown", code: "error" };
}

async function start() {
  const pid = $<HTMLInputElement>("pid").value.trim();
  const ch = await chapter({ paragraph_id: pid });
  const p = ch.paragraphs?.find((x: { id: string }) => x.id === pid);
  const refNums = (new URLSearchParams(location.search).get("refs") ?? "").split(",").map(Number).filter(Boolean);
  // ?built=1 loads the single-file build the Python server serves.
  await bridge?.close().catch(() => undefined);
  bridge = null;
  frame.src = new URLSearchParams(location.search).has("built")
    ? builtUrl
    : "./reader.html";
  await new Promise((r) => frame.addEventListener("load", r, { once: true }));
  ctx = context("inline");
  bridge = new AppBridge(null, { name: "dev-host", version: "0" }, { openLinks: {}, serverTools: {}, message: {}, updateModelContext: { text: {} } } as never, { hostContext: ctx });
  bridge.oncalltool = async ({ name, arguments: args }) => {
    log("callServerTool", name, args ?? {});
    if (name === "get_chapter") { const ch = await chapter(args ?? {}); fake.chapter = ch; return text(JSON.stringify(ch)); }
    if (name === "reader_author" || name === "reader_series") {
      const a = (args ?? {}) as Record<string, string>;
      const path = name === "reader_author" ? `/web/authors/${encodeURIComponent(a.slug)}` : `/web/series/${encodeURIComponent(a.series_id)}`;
      const r = await fetch(path);
      return text(JSON.stringify(r.ok ? await r.json() : { error: "not found", code: "not_found" }));
    }
    if (name.startsWith("reader_")) return text(JSON.stringify(fakeNotes(name, args ?? {})));
    if (name === "web_login") return text(JSON.stringify({ url: `http://localhost:5173/anmelden/fake${String(args?.return_path ?? "")}` }));
    return { ...text(`unknown tool ${name}`), isError: true };
  };
  bridge.onrequestdisplaymode = async ({ mode }) => {
    const ok = ctx.availableDisplayModes?.includes(mode);
    log("requestDisplayMode", mode, ok ? "ok" : "refused");
    if (ok) setMode(mode as "inline" | "fullscreen");
    return { mode: ctx.displayMode ?? "inline" };
  };
  bridge.onmessage = async (m) => { log("sendMessage", m.content); return {}; };
  bridge.onupdatemodelcontext = async (c) => {
    const t = (c.content?.[0] as { text?: string } | undefined)?.text ?? "";
    log("updateModelContext", t.split("\n").slice(1, 3).join(" | ").slice(0, 160));
    return {};
  };
  bridge.onopenlink = async ({ url }) => { log("openLink", url.replace(/fake.*/, "fake…")); return {}; };
  bridge.onsizechange = ({ height }) => { if (ctx.displayMode === "inline" && height) frame.style.height = `${height}px`; };
  bridge.oninitialized = async () => {
    log("initialized");
    await bridge!.sendToolInput({ arguments: { paragraph_id: pid } });
    await bridge!.sendToolResult(p ? {
      content: [{ type: "text", text: "Leser geöffnet" }],
      structuredContent: {
        paragraph_id: pid, source_id: ch.source_id, segment_index: ch.segment_index, paragraph_number: p.number,
        zitierform: `Test, Abs. ${p.number}`, return_url: "", web_path: `/lesen/${ch.source_id}/${ch.segment_index}#${pid}`,
        web_url: "", text: p.html,
        // ?refs=5,4,9 simulates open_reader(refs=…) with these paragraph numbers.
        ...(refNums.length ? { refs: refNums.map((num, i) => {
          const q = ch.paragraphs.find((x: { number: number }) => x.number === num);
          return { n: i + 1, paragraph_id: q?.id, source_id: ch.source_id, segment_index: ch.segment_index,
                   paragraph_number: num, zitierform: `Test, Abs. ${num}`, return_url: "" };
        }), paragraph_id: ch.paragraphs.find((x: { number: number }) => x.number === refNums[0])?.id } : {}),
      },
    } : { ...text("Absatz nicht gefunden"), isError: true });
  };
  await bridge.connect(new PostMessageTransport(frame.contentWindow!, frame.contentWindow!));
}

$("start").onclick = () => void start();
$("inline").onclick = () => setMode("inline");
$("width").onchange = $("theme").onchange = $("full").onchange = () => setMode((ctx.displayMode as "inline") ?? "inline");
$("go").onclick = async () => {
  const r = await bridge?.callTool({ name: "go_to_paragraph", arguments: { paragraph_number: Number($<HTMLInputElement>("n").value) } });
  log("go_to_paragraph →", r);
};
