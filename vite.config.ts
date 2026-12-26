import { defineConfig } from 'vite';

// `base` lets the same build run at the domain root or under /<repo>/ on GitHub Pages.
export default defineConfig({
  base: process.env.BASE_PATH ?? '/',
  build: {
    target: 'es2022',
    sourcemap: false,
    chunkSizeWarningLimit: 800,
  },
  worker: { format: 'es' },
  server: { port: 5173 },
});
