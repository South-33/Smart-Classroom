import { defineConfig, loadEnv } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, ".", "");
  const target = env.SMARTCAMPUS_REMOTE_URL?.trim();
  const shared = mode === "shared";
  const token = !shared && env.SMARTCAMPUS_REMOTE_TOKEN?.trim();
  return {
    plugins: [react()],
    cacheDir: shared ? "output/vite-shared" : "output/vite-operator",
    clearScreen: false,
    server: {
      port: 1420,
      strictPort: true,
      proxy: target ? {
        "/api": {
          target,
          changeOrigin: true,
          configure(proxy) {
            if (!shared) return;
            // Keep the PIN exchange on the shared listener. Translate only our local dev origin.
            proxy.on("proxyReq", (out, req) => {
              if (req.headers.origin === "http://" + req.headers.host) {
                out.setHeader("Origin", new URL(target).origin);
              }
            });
          },
          headers: token ? { Authorization: `Bearer ${token}` } : undefined,
        },
      } : undefined,
    },
  };
});
