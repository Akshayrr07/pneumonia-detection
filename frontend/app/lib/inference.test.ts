/** Upload checks, resize and hierarchy, with no browser and no models. */
import assert from "node:assert/strict";
import { describe, it } from "node:test";

import { percent } from "./format.js";
import { fileError, inspectImage, resizeToModel, toTensorData } from "./image.js";
import { diagnose } from "./pipeline.js";

const PILLOW_CHECKSUM = 417782459;

const file = (name: string, type: string, size = 1) =>
  new File([new Uint8Array(size)], name, { type });

function png(width: number, height: number, extra: string[] = []) {
  const chunk = (name: string, data: number[]) => {
    const bytes = new Uint8Array(12 + data.length);
    new DataView(bytes.buffer).setUint32(0, data.length);
    bytes.set([...name].map((c) => c.charCodeAt(0)), 4);
    bytes.set(data, 8);
    return [...bytes];
  };
  const be = (n: number) => [n >>> 24, (n >>> 16) & 255, (n >>> 8) & 255, n & 255];
  return new Uint8Array([
    0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a,
    ...chunk("IHDR", [...be(width), ...be(height), 8, 2, 0, 0, 0]),
    ...extra.flatMap((name) => chunk(name, [...be(2), ...be(0)])),
  ]);
}

describe("upload checks", () => {
  it("enforces type, extension and size", () => {
    assert.equal(fileError(file("a.png", "image/png")), null);
    assert.match(fileError(file("a.gif", "image/gif"))!, /Unsupported file type/);
    assert.match(fileError(file("a.bmp", "image/png"))!, /Unsupported extension/);
    assert.match(fileError(file("a.png", "image/png", 10 * 1024 * 1024 + 1))!, /too large/);
  });

  it("enforces dimensions, format and frame count, and drops EXIF and ICC", () => {
    assert.equal(inspectImage(png(100, 50)).width, 100);
    assert.throws(() => inspectImage(png(9000, 10)), /dimensions exceed/);
    assert.throws(() => inspectImage(png(8000, 8000)), /dimensions exceed/);
    assert.throws(() => inspectImage(png(10, 10, ["acTL"])), /Multi-frame/);
    assert.throws(() => inspectImage(new Uint8Array(20)), /Unsupported image format/);
    const stripped = inspectImage(png(10, 10, ["eXIf", "iCCP", "gAMA"])).parts;
    assert.equal(stripped.reduce((n, p) => n + p.length, 0), png(10, 10).length);

    const jpeg = new Uint8Array([
      0xff, 0xd8,
      0xff, 0xe1, 0, 8, 0x45, 0x78, 0x69, 0x66, 0, 0,
      0xff, 0xe2, 0, 14, 0x49, 0x43, 0x43, 0x5f, 0x50, 0x52, 0x4f, 0x46, 0x49, 0x4c, 0x45, 0,
      0xff, 0xc0, 0, 11, 8, 0, 20, 0, 30, 1, 1, 0x11, 0,
      0xff, 0xda, 0, 2,
    ]);
    const result = inspectImage(jpeg);
    assert.deepEqual([result.width, result.height], [30, 20]);
    assert.equal(result.parts.reduce((n, p) => n + p.length, 0), jpeg.length - 10 - 16);
  });
});

describe("preprocessing", () => {
  // Expected values: PIL Image.resize((224, 224), BILINEAR) on the same pattern.
  it("matches Pillow's antialiased bilinear resize", () => {
    const [width, height] = [301, 517];
    const rgb = resizeToModel(width, height, (top, rows) => {
      const data = new Uint8ClampedArray(width * rows * 4);
      for (let y = 0; y < rows; y++) {
        for (let x = 0; x < width; x++) {
          data.fill((x * 7 + (top + y) * 13) % 256, (y * width + x) * 4, (y * width + x) * 4 + 3);
        }
      }
      return data;
    });
    let checksum = 0;
    rgb.forEach((value, i) => (checksum = (checksum + value * ((i % 251) + 1)) % 1_000_000_007));
    assert.equal(checksum, PILLOW_CHECKSUM);
    assert.equal(toTensorData(rgb).length, 3 * 224 * 224);
  });
});

describe("hierarchy", () => {
  const never = async (): Promise<number[]> => assert.fail("subtype must not run");

  it("stops at Normal", async () => {
    const result = await diagnose([2, 0], never);
    assert.equal(result.primary_prediction, "Normal");
    assert.equal(result.subtype_prediction, null);
    assert.deepEqual(Object.keys(result.probabilities), ["Normal", "Pneumonia"]);
    assert.equal(result.heatmap_b64, null);
  });

  it("runs the subtype at the 0.5 threshold, ties going to Bacterial", async () => {
    const result = await diagnose([1, 1], async () => [3, 3]);
    assert.equal(result.primary_prediction, "Pneumonia");
    assert.equal(result.primary_confidence, 0.5);
    assert.equal(result.subtype_prediction, "Bacterial Pneumonia");
    assert.equal((await diagnose([0, 1], async () => [0, 1])).subtype_prediction, "Viral Pneumonia");
  });

  it("rejects a broken model output", async () => {
    await assert.rejects(() => diagnose([NaN, 0], never), /invalid output/);
  });
});

describe("percent", () => {
  it("never rounds a probability to certainty", () => {
    assert.deepEqual([1, 0.9999999, 0.9994, 0.5, 0.0005001, 0.0004, 0].map(percent), [
      "over 99.9%", "over 99.9%", "99.9%", "50.0%", "0.1%", "under 0.1%", "under 0.1%",
    ]);
  });
});
