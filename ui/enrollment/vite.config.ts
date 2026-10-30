import { fileURLToPath } from "node:url";
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import { FACE_ASSETS } from "./src/faceAssets.ts";

const projectRoot = fileURLToPath(new URL(".", import.meta.url));

export default defineConfig({
  plugins: [react(), {
    name: "preload-face-assets",
    transformIndexHtml() {
      return [FACE_ASSETS.model, FACE_ASSETS.wasm + "/vision_wasm_internal.wasm"].map((href) => ({
        tag: "link", injectTo: "head" as const,
        attrs: { rel: "preload", as: "fetch", href, crossorigin: "anonymous", fetchpriority: "low" },
      }));
    },
  }],
  build: {
    rollupOptions: {
      input: {
        main: `${projectRoot}index.html`,
      },
    },
  },
  css: {
    postcss: {
      plugins: []
    }
  }
});
