import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

// The studio's Python server serves the built app, and in development Vite forwards the API
// and TensorBoard to it (gf-studio on its default port).
const studio = "http://127.0.0.1:8765";

export default defineConfig({
  plugins: [react()],
  build: {
    outDir: "../genesis_forge_studio/static",
    emptyOutDir: true,
    // The licenses of the libraries that end up in the build, which have to go with it
    license: { fileName: "THIRD_PARTY_LICENSES.md" },
    // The builder's chunk is mostly three.js, served locally and loaded only when it's opened
    chunkSizeWarningLimit: 1100,
  },
  server: {
    proxy: {
      "/api": studio,
      "/tensorboard": studio,
    },
  },
  test: {
    environment: "jsdom",
    setupFiles: "./src/shared/testSetup.ts",
  },
});
