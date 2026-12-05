import tailwindcss from '@tailwindcss/vite';
import react from '@vitejs/plugin-react';
import { loadEnv } from 'vite';
import { defineConfig } from 'vitest/config';

/**
 * Vite dev server (:5173) + `/api` proxy to the separated FastAPI backend (:8080),
 * production bundle build, and Vitest (jsdom) unit test configuration.
 *
 * Environment variables (shell env or frontend/.env*):
 * - WEB_HOST / WEB_PORT          : dev server bind address / port (default 0.0.0.0:5173)
 * - WEB_ALLOWED_HOSTS            : comma-separated extra hostnames the dev/preview server accepts,
 *                                  e.g. a load balancer / reverse proxy domain (localhost and IP
 *                                  addresses are always accepted)
 * - VITE_API_PROXY_TARGET        : backend origin for the dev/preview proxy
 *                                  (default http://127.0.0.1:${API_PORT:-8080})
 * - VITE_API_BASE_URL            : absolute API origin baked into the bundle; when unset the SPA
 *                                  calls relative `/api/v1/...` and relies on this proxy / nginx.
 */
export default defineConfig(({ mode }) => {
  const env = { ...loadEnv(mode, process.cwd(), ''), ...process.env };
  const apiPort = env.API_PORT?.trim() || '8080';
  const proxyTarget = env.VITE_API_PROXY_TARGET?.trim() || `http://127.0.0.1:${apiPort}`;
  const webPort = Number.parseInt(env.WEB_PORT?.trim() || '5173', 10) || 5173;
  const allowedHosts = (env.WEB_ALLOWED_HOSTS ?? '')
    .split(',')
    .map((host) => host.trim())
    .filter(Boolean);

  const apiProxy = {
    '/api': {
      target: proxyTarget,
      changeOrigin: true,
    },
  };

  return {
    plugins: [react(), tailwindcss()],
    server: {
      host: env.WEB_HOST?.trim() || '0.0.0.0',
      port: webPort,
      strictPort: true,
      allowedHosts,
      proxy: apiProxy,
    },
    preview: {
      port: 4173,
      strictPort: true,
      allowedHosts,
      proxy: apiProxy,
    },
    build: {
      outDir: 'dist',
      sourcemap: false,
      chunkSizeWarningLimit: 800,
    },
    test: {
      environment: 'jsdom',
      include: ['src/**/*.test.{ts,tsx}'],
      setupFiles: ['./src/test/setup.ts'],
      css: false,
      restoreMocks: true,
    },
  };
});
