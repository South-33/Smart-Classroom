import { defineConfig, loadEnv } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, ".", "");
  const target = env.SMARTCAMPUS_REMOTE_URL?.trim();
  const token = env.SMARTCAMPUS_REMOTE_TOKEN?.trim();
  return {
    plugins: [react()],
    clearScreen: false,
    server: {
      port: 1420,
      strictPort: true,
      proxy: target ? {
        "/api": {
          target,
          changeOrigin: true,
          headers: token ? { Authorization: `Bearer ${token}` } : undefined,
        },
      } : undefined,
    },
  };
});
