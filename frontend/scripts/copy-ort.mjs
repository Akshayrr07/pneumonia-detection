// Self-host the CPU-only ONNX Runtime binary (runs before `dev` and `build`).
import { copyFileSync, mkdirSync } from "node:fs";

const name = "ort-wasm-simd-threaded.wasm";
mkdirSync(new URL("../public/ort/", import.meta.url), { recursive: true });
copyFileSync(
  new URL(`../node_modules/onnxruntime-web/dist/${name}`, import.meta.url),
  new URL(`../public/ort/${name}`, import.meta.url)
);
