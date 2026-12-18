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

async function start() {
  const pid = $<HTMLInputElement>("pid").value.trim();
  const ch = await chapter({ paragraph_id: pid });
  const p = ch.paragraphs?.find((x: { id: string }) => x.id === pid);
  // ?built=1 loads the single-file build the Python server serves.
  frame.src = new URLSearchParams(location.search).has("built")
    ? builtUrl
    : "./reader.html";
  await new Promise((r) => frame.addEventListener("load", r, { once: true }));
  ctx = context("inline");
  bridge = new AppBridge(null, { name: "dev-host", version: "0" }, { openLinks: {}, serverTools: {}, message: {} } as never, { hostContext: ctx });
  bridge.oncalltool = async ({ name, arguments: args }) => {
    log("callServerTool", name, args ?? {});
    if (name === "get_chapter") return text(JSON.stringify(await chapter(args ?? {})));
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
