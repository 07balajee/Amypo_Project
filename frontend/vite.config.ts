import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig({
  plugins: [react()],
  server: {
    port: 8501,
    host: '127.0.0.1',
    proxy: {
      '/router-api': {
        target: 'http://127.0.0.1:8000',
        changeOrigin: true,
        rewrite: (path) => path.replace(/^\/router-api/, '/api/v1'),
      },
      '/qa-api': {
        target: 'http://127.0.0.1:8001',
        changeOrigin: true,
        rewrite: (path) => path.replace(/^\/qa-api/, '/api/v1'),
      },
    },
  },
})
