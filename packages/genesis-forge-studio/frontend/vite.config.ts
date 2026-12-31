import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

// The studio's Python server serves the built app, and in development Vite forwards the API
// and TensorBoard to it (gf-studio on its default port).
const studio = "http://127.0.0.1:8765";

// three.js, the libraries that draw it with React, and the ones only those use. If one is
// missing here, the 3D chunk and the builder's import each other.
const threeLibraries =
  /node_modules[\\/](three|three-stdlib|@react-three|react-reconciler|its-fine|zustand|suspend-react|debounce|@babel)[\\/]/;

export default defineConfig({
  plugins: [react()],
  build: {
    outDir: "../genesis_forge_studio/static",
    emptyOutDir: true,
    // The licenses of the libraries that end up in the build, which have to go with it
    license: { fileName: "THIRD_PARTY_LICENSES.md" },
    rolldownOptions: {
      output: {
        codeSplitting: {
          // React is used by the whole app, so it stays out of the 3D chunk. Otherwise every
          // page would load three.js to get it.
          includeDependenciesRecursively: false,
          groups: [{ name: "three", test: threeLibraries }],
        },
      },
    },
    // The 3D chunk is about 930 kB. It's served locally, and loaded only with the builder.
    chunkSizeWarningLimit: 1000,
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
