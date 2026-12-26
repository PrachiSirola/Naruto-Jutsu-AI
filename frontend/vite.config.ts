import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// `npm run dev` serves the page; the Python engine (scripts/run_server.py) serves the data.
export default defineConfig({
  plugins: [react()],
  server: {
    host: "127.0.0.1",
    proxy: {
      "/api": "http://127.0.0.1:8000",
      "/ws": { target: "ws://127.0.0.1:8000", ws: true },
    },
  },
});
