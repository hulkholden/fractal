import { defineConfig } from "cf/config";

export default defineConfig({
  worker: {
    name: "fractal",
    compatibilityDate: "2026-12-30",
    domains: ["fractal.holden.dev"],
  },
});
