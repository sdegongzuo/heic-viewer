import esbuild from "esbuild";
import fs from "fs";
import path from "path";
import process from "process";
import { builtinModules } from "module";

const prod = (process.argv[2] === "production");

async function build() {
  // 1. Prefer SIMD128-compiled libheif if present in vendor/libheif-simd/, otherwise fall back to npm libheif-js.
  const simdDir = path.resolve("vendor/libheif-simd");
  const simdWasm = path.join(simdDir, "libheif.wasm");
  const simdJs = path.join(simdDir, "libheif.js");
  const useSimd = fs.existsSync(simdWasm) && fs.existsSync(simdJs);

  const wasmPath = useSimd
    ? simdWasm
    : path.resolve("node_modules/libheif-js/libheif-wasm/libheif.wasm");
  const libheifJsPath = useSimd
    ? simdJs
    : path.resolve("node_modules/libheif-js/libheif-wasm/libheif.js");

  console.log(`[heic-viewer] Using ${useSimd ? "SIMD128" : "baseline"} libheif WASM: ${path.relative(process.cwd(), wasmPath)}`);

  // Emit libheif.wasm alongside main.js so Obsidian doesn't parse a 1.5MB Base64 string at startup.
  fs.copyFileSync(wasmPath, path.resolve("libheif.wasm"));

  // 2. Bundle worker.ts (uses libheif.js glue without embedded base64 WASM) into a compact inline IIFE string.
  const libheifAndNodeStubsPlugin = {
    name: "libheif-and-node-stubs",
    setup(build) {
      build.onResolve({ filter: /^libheif-js\/libheif-wasm\/libheif\.js$/ }, () => ({
        path: libheifJsPath,
      }));
      build.onResolve({ filter: /^(fs|path|crypto|url)$/ }, (args) => ({
        path: args.path,
        namespace: "empty-node-builtin",
      }));
      build.onLoad({ filter: /.*/, namespace: "empty-node-builtin" }, () => ({
        contents: "module.exports = {};",
        loader: "js",
      }));
    },
  };

  const workerResult = await esbuild.build({
    entryPoints: ["worker.ts"],
    bundle: true,
    write: false,
    platform: "browser",
    format: "iife",
    target: "es2020",
    minify: prod,
    treeShaking: true,
    plugins: [libheifAndNodeStubsPlugin],
    logLevel: "info",
  });

  const workerCode = workerResult.outputFiles[0].text;

  // 2b. Bundle lightweight WebCodecs worker (zero WASM) into an inline IIFE string.
  const webCodecsWorkerResult = await esbuild.build({
    entryPoints: ["webcodecs-worker.ts"],
    bundle: true,
    write: false,
    platform: "browser",
    format: "iife",
    target: "es2020",
    minify: prod,
    treeShaking: true,
    logLevel: "info",
  });

  const webCodecsWorkerCode = webCodecsWorkerResult.outputFiles[0].text;

  // 3. Bundle main.ts with the compiled worker strings and shared WASM binary injected.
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
      __HEIC_WEBCODECS_WORKER_CODE__: JSON.stringify(webCodecsWorkerCode),
    },
    outfile: "main.js",
  });
}

build().catch((err) => {
  console.error(err);
  process.exit(1);
});
