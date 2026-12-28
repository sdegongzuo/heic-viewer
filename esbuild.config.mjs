import esbuild from "esbuild";
import process from "process";
import { builtinModules } from "module";

const prod = (process.argv[2] === "production");

async function build() {
  // 1. Bundle worker.ts (with libheif-js/wasm-bundle) into a single inline IIFE string.
  const workerResult = await esbuild.build({
    entryPoints: ["worker.ts"],
    bundle: true,
    write: false,
    platform: "browser",
    format: "iife",
    target: "es2020",
    minify: prod,
    treeShaking: true,
    logLevel: "info",
  });

  const workerCode = workerResult.outputFiles[0].text;

  // 2. Bundle main.ts with the compiled worker string injected as __HEIC_WORKER_CODE__.
  await esbuild.build({
    entryPoints: ["main.ts"],
    bundle: true,
    external: [
      "obsidian",
      "electron",
      "@codemirror/autocomplete",
      "@codemirror/collab",
      "@codemirror/commands",
      "@codemirror/language",
      "@codemirror/lint",
      "@codemirror/search",
      "@codemirror/state",
      "@codemirror/view",
      "@lezer/common",
      "@lezer/highlight",
      "@lezer/lr",
      ...builtinModules,
    ],
    format: "cjs",
    target: "es2020",
    minify: prod,
    logLevel: "info",
    sourcemap: prod ? false : "inline",
    treeShaking: true,
    define: {
      __HEIC_WORKER_CODE__: JSON.stringify(workerCode),
    },
    outfile: "main.js",
  });
}

build().catch(() => process.exit(1));