import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";

const pagePath = new URL("./page.tsx", import.meta.url);
const source = await readFile(pagePath, "utf8");

test("upload uses a native label instead of a nested interactive dropzone", () => {
  assert.match(source, /<label className="dropzone-label"/);
  assert.match(source, /<input[\s\S]*type="file"/);
  assert.doesNotMatch(source, /role="button"/);
  assert.doesNotMatch(source, /onKeyDown/);
});

test("file input is disabled during prediction and progress has accessible semantics", () => {
  assert.match(source, /disabled=\{loading\}/);
  assert.match(source, /role="progressbar"/);
  assert.match(source, /aria-valuenow=\{boundedValue\}/);
  assert.match(source, /aria-valuemin=\{0\}/);
  assert.match(source, /aria-valuemax=\{100\}/);
  assert.match(source, /aria-live="polite"/);
  assert.match(source, /role="alert"/);
  assert.match(source, /aria-valuetext=\{label/);
  assert.match(source, /aria-disabled=\{loading\}/);
  assert.match(source, /aria-busy=\{loading\}/);
});

test("dropzone implements drag and drop while prediction is active", () => {
  assert.match(source, /onDragEnter=\{onDragEnter\}/);
  assert.match(source, /onDragOver=\{onDragOver\}/);
  assert.match(source, /onDragLeave=\{onDragLeave\}/);
  assert.match(source, /onDrop=\{onDrop\}/);
  assert.match(source, /event\.preventDefault\(\)/);
  assert.match(source, /if \(loadingRef\.current\)/);
  assert.match(source, /dataTransfer\.files/);
});

test("stale prediction updates are ignored", () => {
  assert.match(source, /requestId !== activeRequestIdRef\.current/);
  assert.match(source, /activeRequestIdRef\.current\+\+/);
});

test("analysis waits for the models and a failed load can be retried", () => {
  assert.match(source, /disabled=\{!modelsReady\}/);
  assert.match(source, /Models unavailable: \{modelError\}/);
  assert.match(source, /onClick=\{retryModels\}/);
});

test("removing an image resets the native file input value", () => {
  assert.match(source, /fileInputRef\.current\.value = ""/);
  assert.match(source, /<label className="dropzone-label"/);
  assert.match(source, /aria-label="Remove selected image"/);
});

test("shipped metrics and their limits are shown", () => {
  for (const text of ["97.40%", "98.90%", "93.50%", "77.12%", "81.11%", "884"]) {
    assert.ok(source.includes(text), text);
  }
  assert.match(source, /wrong in about 1 of 4 pneumonia/);
  assert.match(source, /same\s+sources/);
  assert.match(source, /CC BY 4.0/);
});

test("upload flow includes a truthful privacy notice", () => {
  assert.match(source, /Your image stays on this device/);
  assert.match(source, /never uploaded or\s+stored/);
  assert.match(source, /not a medical device/);
  assert.doesNotMatch(source, /backend/i);
});

test("headline figures match the training run's metrics.json", async () => {
  const metrics = JSON.parse(await readFile(new URL("./data/metrics.json", import.meta.url), "utf8"));
  const shown = [
    metrics.binary.accuracy,
    metrics.binary.sensitivity,
    metrics.binary.specificity,
    metrics.subtype.accuracy,
    metrics.end_to_end.accuracy,
  ];
  for (const value of shown) assert.ok(source.includes(`${(value * 100).toFixed(2)}%`), String(value));
});
