// Run after `npm run build`, before every deploy. Fails unless out/ holds the
// approved models and fits Cloudflare Pages.
import { createHash } from "node:crypto";
import { existsSync, readdirSync, readFileSync, statSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

const root = fileURLToPath(new URL("..", import.meta.url));
const out = join(root, "out");
const problems = [];

// models.sha256 lists the trained models cleared for release. Anything else,
// including an untrained stand-in, is refused.
const approved = new Map(
  readFileSync(join(root, "models.sha256"), "utf8")
    .split("\n")
    .map((line) => line.match(/^([0-9a-f]{64}) [ *](\S+)$/))
    .filter(Boolean)
    .map((match) => [match[2], match[1]])
);

for (const name of ["binary.onnx", "subtype.onnx"]) {
  const path = join(out, "models", name);
  if (!existsSync(path)) {
    problems.push(`missing: out/models/${name}`);
    continue;
  }
  const hash = createHash("sha256").update(readFileSync(path)).digest("hex");
  if (approved.get(name) !== hash) {
    problems.push(`stand-in or unapproved: out/models/${name} (sha256 ${hash}) is not in models.sha256`);
  }
}

if (!existsSync(join(out, "index.html"))) problems.push("missing: out/index.html (run npm run build)");
if (!existsSync(join(out, "ort", "ort-wasm-simd-threaded.wasm"))) problems.push("missing: out/ort/ runtime");

for (const entry of existsSync(out) ? readdirSync(out, { recursive: true }) : []) {
  const stats = statSync(join(out, entry));
  if (stats.isFile() && stats.size > 25 * 1024 * 1024) {
    problems.push(`over 25 MiB: out/${entry} (${(stats.size / 1024 / 1024).toFixed(1)} MiB)`);
  }
}

if (problems.length) {
  console.error("NOT deployable:\n  " + problems.join("\n  "));
  process.exit(1);
}
console.log("Deploy check passed.");
