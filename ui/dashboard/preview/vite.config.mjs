import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

const target = process.env.SMARTCAMPUS_REMOTE_URL;

export default defineConfig({
  cacheDir: target?.startsWith("https:") ? "output/vite-shared" : "output/vite-operator",
  plugins: [react()],
  build: { outDir: "output/preview-build", rollupOptions: { input: "preview/index.html" } },
  server: {
    proxy: target
      ? {
          "/api": {
            target,
            changeOrigin: true,
            // Keep the PIN exchange on the shared listener. Only translate the local preview's own origin.
            configure(proxy) {
              proxy.on("proxyReq", (out, req) => {
                if (req.headers.origin === "http://" + req.headers.host) {
                  out.setHeader("Origin", new URL(target).origin);
                }
              });
            },
          },
        }
      : undefined,
  },
});
