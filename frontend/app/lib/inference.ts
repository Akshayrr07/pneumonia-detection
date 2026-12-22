/** Both models run in the browser; the image never leaves the device. */
import type { InferenceSession, Tensor } from "onnxruntime-web/wasm";

import { preprocess, SIZE } from "./image";
import { diagnose } from "./pipeline";
import type { PredictResponse } from "./types";

// Copied into public/ by scripts/copy-ort.mjs, plus the two exported models.
const ASSETS = [
  { url: "/ort/ort-wasm-simd-threaded.wasm", name: "inference runtime", bytes: 15_000_000 },
  { url: "/models/binary.onnx", name: "pneumonia model", bytes: 10_000_000 },
  { url: "/models/subtype.onnx", name: "subtype model", bytes: 10_000_000 },
];

export type LoadProgress = (percent: number, stage: string) => void;
type Sessions = [InferenceSession, InferenceSession];
// Imported on demand: the runtime cannot be evaluated during static prerendering.
const runtime = () => import("onnxruntime-web/wasm");

async function download(
  url: string,
  name: string,
  estimate: number,
  onFraction: (fraction: number) => void
): Promise<Uint8Array<ArrayBuffer>> {
  const res = await fetch(url);
  // A static host may answer a missing file with an HTML page.
  if (!res.ok || !res.body || res.headers.get("content-type")?.includes("text/html")) {
    throw new Error(`The ${name} is missing from this site (${url}, HTTP ${res.status}).`);
  }
  // With compression Content-Length is the wire size, so this is approximate.
  const total = Number(res.headers.get("content-length")) || estimate;
  const reader = res.body.getReader();
  const chunks: Uint8Array<ArrayBuffer>[] = [];
  let received = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    received += value.length;
    onFraction(Math.min(1, received / total));
  }
  return new Uint8Array(await new Blob(chunks).arrayBuffer());
}

let loading: Promise<Sessions> | null = null;
let report: LoadProgress | undefined;

/** Download and initialise once; a failed load can be retried. */
export function loadModels(onProgress?: LoadProgress): Promise<Sessions> {
  report = onProgress;
  loading ??= (async () => {
    const files: Uint8Array<ArrayBuffer>[] = [];
    for (const [index, asset] of ASSETS.entries()) {
      files.push(
        await download(asset.url, asset.name, asset.bytes, (fraction) =>
          report?.(Math.round(((index + fraction) / ASSETS.length) * 100), `Downloading the ${asset.name}...`)
        )
      );
    }
    report?.(100, "Starting the models...");
    const ort = await runtime();
    ort.env.wasm.numThreads = 1; // no cross-origin isolation headers needed
    ort.env.wasm.wasmBinary = files[0];
    const binary = await ort.InferenceSession.create(files[1]);
    const subtype = await ort.InferenceSession.create(files[2]);
    return [binary, subtype] as Sessions;
  })().catch((error: unknown) => {
    loading = null;
    throw error;
  });
  return loading;
}

async function logits(session: InferenceSession, input: Tensor): Promise<Float32Array> {
  const output = await session.run({ input });
  return output.logits.data as Float32Array;
}

// Let the progress bar paint before synchronous work blocks the main thread.
// shortcut: runs on the main thread; move to a worker if slow phones stutter.
const paint = () => new Promise((resolve) => setTimeout(resolve, 30));

export async function predict(file: File, onProgress?: LoadProgress): Promise<PredictResponse> {
  const [binary, subtype] = await loadModels();
  onProgress?.(20, "Preparing the image...");
  await paint();
  const { Tensor } = await runtime();
  const input = new Tensor("float32", await preprocess(file), [1, 3, SIZE, SIZE]);
  onProgress?.(60, "Analyzing on this device...");
  await paint();
  return diagnose(await logits(binary, input), () => logits(subtype, input));
}
