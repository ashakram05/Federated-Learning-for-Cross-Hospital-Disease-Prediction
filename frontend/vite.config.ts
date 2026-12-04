import { defineConfig } from "vitest/config";
import react from "@vitejs/plugin-react";

// Relative base so the built app can be opened from any static host path.
export default defineConfig({
  base: "./",
  plugins: [react()],
  test: { environment: "node" },
});
