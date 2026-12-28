import { defineConfig, type Plugin } from "vite";

// The page may only talk to the site it came from. Only in the build: the dev server needs inline scripts.
const policy: Plugin = {
  name: "content-security-policy",
  apply: "build",
  transformIndexHtml: () => [
    {
      tag: "meta",
      injectTo: "head-prepend",
      attrs: {
        "http-equiv": "Content-Security-Policy",
        content: [
          "default-src 'none'",
          "script-src 'self' 'wasm-unsafe-eval'",
          "worker-src 'self'",
          "connect-src 'self'",
          "style-src 'self' 'unsafe-inline'",
          "font-src 'self' data:",
          "img-src 'self' blob: data:",
          "base-uri 'none'",
          "form-action 'none'",
        ].join("; "),
      },
    },
  ],
};

export default defineConfig({
  base: "./", // works in any folder, such as /ask-your-pdfs/ on GitHub Pages
  plugins: [policy],
  worker: { format: "es" },
  build: { target: "es2022", chunkSizeWarningLimit: 1000 },
  test: { include: ["src/**/*.test.ts"] },
} as import("vite").UserConfig);
