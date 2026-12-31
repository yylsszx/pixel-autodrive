import { defineConfig } from 'vite';

// 相对路径 base：同一份构建产物可直接部署到 Cloudflare Pages / GitHub Pages / 任意子路径。
export default defineConfig({
  base: './',
  build: {
    target: 'es2022',
    sourcemap: false,
    chunkSizeWarningLimit: 1500,
  },
  worker: {
    format: 'es',
  },
  server: {
    host: '0.0.0.0',
    port: 5173,
    strictPort: true,
  },
});
