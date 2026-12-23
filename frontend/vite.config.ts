import { defineConfig } from 'vite';

export default defineConfig({
  build: { outDir: 'dist', assetsDir: 'assets', sourcemap: false, target: 'es2022', chunkSizeWarningLimit: 900 },
  server: {
    host: '127.0.0.1',
    port: 5179,
    proxy: { '/api': 'http://127.0.0.1:8790', '/ws': { target: 'ws://127.0.0.1:8790', ws: true } },
  },
});
