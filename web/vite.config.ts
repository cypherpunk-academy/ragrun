import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Local dev: /web is proxied to the ragrun dev server, so no CORS setup is needed.
const api = process.env.RAGRUN_DEV_API || "http://localhost:8000";

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    // book.css lives in the ragrun reader (one design system for both readers).
    fs: { allow: [".."] },
    proxy: { "/web": { target: api, changeOrigin: true } },
  },
});
