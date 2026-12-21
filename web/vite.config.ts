import { defineConfig } from "vite";

// Dev: `npm run dev` on :5173, proxying the API and scan socket to the Python server on :8000.
// Build: `npm run build` writes to server/static/app, which the server serves at /.
export default defineConfig({
  server: {
    port: 5173,
    proxy: {
      "/api": "http://127.0.0.1:8000",
      "/ws": { target: "ws://127.0.0.1:8000", ws: true },
    },
  },
  build: { outDir: "../server/static/app", emptyOutDir: true },
});
