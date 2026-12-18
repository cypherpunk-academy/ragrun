// Builds the Philo reader as one self-contained HTML file for the MCP App resource
// (ui://philo/reader). Output goes to the Python server, which serves it as is.
import { resolve } from "node:path";
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import { viteSingleFile } from "vite-plugin-singlefile";

export default defineConfig({
  root: resolve(__dirname, "src/mcp-app"),
  plugins: [react(), viteSingleFile()],
  server: { fs: { allow: [resolve(__dirname, "..")] } },
  build: {
    outDir: resolve(__dirname, "../app/mcp_server/ui"),
    emptyOutDir: false,
    rollupOptions: { input: resolve(__dirname, "src/mcp-app/reader.html") },
  },
});
