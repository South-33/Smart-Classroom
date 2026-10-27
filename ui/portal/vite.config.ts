import { defineConfig, loadEnv } from "vite";

export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, ".", "");
  return {
    clearScreen: false,
    server: {
      port: 1421,
      strictPort: true,
      proxy: {
        "/api": {
          target: env.SMARTCAMPUS_PORTAL_URL?.trim() || "http://127.0.0.1:8766",
          changeOrigin: true,
        },
      },
    },
  };
});
