import { fileURLToPath } from "node:url";
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

const projectRoot = fileURLToPath(new URL(".", import.meta.url));

export default defineConfig({
  plugins: [react()],
  build: {
    rollupOptions: {
      input: {
        main: `${projectRoot}index.html`,
        researchEnrollment: `${projectRoot}research-enrollment.html`,
      },
    },
  },
  css: {
    postcss: {
      plugins: []
    }
  }
});
