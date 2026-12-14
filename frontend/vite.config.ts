import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

export default defineConfig({
  plugins: [react()],
  build: {
    rollupOptions: {
      output: {
        manualChunks: {
          three: ['three'],
          vendor: ['react', 'react-dom', 'lucide-react', 'qrcode.react'],
        },
      },
    },
  },
  server: {
    // Proxy WebSocket to SAM backend (optional, can connect directly)
    proxy: {
      '/ws': {
        target: 'ws://127.0.0.1:8899',
        ws: true,
        changeOrigin: true,
        rewrite: (path) => path.replace(/^\/ws/, ''),
      },
    },
  },
});
