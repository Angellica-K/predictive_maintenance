import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'

// https://vite.dev/config/
export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    // Forwards fetch("/api/...") calls from the React dev server to the
    // local Flask backend (realtime_server.py, python -> port 5001) that
    // powers the "Realtime Data & Retrain" navbar module. Avoids any CORS
    // setup - the browser only ever talks to the Vite origin.
    proxy: {
      "/api": {
        target: "http://localhost:5001",
        changeOrigin: true,
      },
    },
  },
})
