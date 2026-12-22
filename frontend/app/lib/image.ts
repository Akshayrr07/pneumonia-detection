/**
 * Pure image handling: upload checks and the preprocessing of
 * src/data/transforms.py::get_inference_transform, reproduced on raw pixels.
 */
export const MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024;
const MAX_SIDE = 8192;
const MAX_PIXELS = 40_000_000;
const MIME_TYPES = ["image/jpeg", "image/png", "image/jpg"];
const EXTENSIONS = [".jpg", ".jpeg", ".png"];

export const SIZE = 224;
const MEAN = [0.485, 0.456, 0.406].map(Math.fround);
const STD = [0.229, 0.224, 0.225].map(Math.fround);
const PRECISION_BITS = 22; // Pillow's fixed point for 8-bit resampling

/** Checks that need only the File object. Returns an error message or null. */
export function fileError(file: File): string | null {
  if (!MIME_TYPES.includes(file.type)) {
    return `Unsupported file type: ${file.type || "unknown"}. Please upload a JPG or PNG image.`;
  }
  const dot = file.name.lastIndexOf(".");
  const extension = dot > 0 ? file.name.slice(dot).toLowerCase() : "";
  if (extension && !EXTENSIONS.includes(extension)) {
    return `Unsupported extension: ${extension}. Please upload a JPG or PNG image.`;
  }
  if (file.size > MAX_FILE_SIZE_BYTES) {
    return `File too large: ${(file.size / 1024 / 1024).toFixed(2)} MB. Maximum is 10 MB.`;
  }
  return null;
}

/**
 * Read the real format and dimensions before decoding, enforce the limits, and
 * drop EXIF and colour-profile blocks: PIL ignores both, browsers may apply
 * them (WebKit applies ICC profiles even with colorSpaceConversion "none").
 */
export function inspectImage(bytes: Uint8Array): {
  type: "image/jpeg" | "image/png";
  width: number;
  height: number;
  parts: Uint8Array<ArrayBuffer>[];
} {
  const data = bytes as Uint8Array<ArrayBuffer>;
  const view = new DataView(data.buffer, data.byteOffset, data.byteLength);
  const ascii = (at: number, length: number) =>
    String.fromCharCode(...data.subarray(at, at + length));
  const parts: Uint8Array<ArrayBuffer>[] = [];
  let kept = 0;
  const drop = (from: number, to: number) => {
    parts.push(data.subarray(kept, from));
    kept = to;
  };
  let type: "image/jpeg" | "image/png";
  let width = 0;
  let height = 0;

  if (data.length > 8 && view.getUint32(0) === 0x89504e47 && view.getUint32(4) === 0x0d0a1a0a) {
    type = "image/png";
    for (let at = 8; at + 12 <= data.length; ) {
      const next = at + 12 + view.getUint32(at);
      const chunk = ascii(at + 4, 4);
      if (chunk === "IHDR") {
        width = view.getUint32(at + 8);
        height = view.getUint32(at + 12);
      } else if (chunk === "acTL" && view.getUint32(at + 8) > 1) {
        throw new Error("Multi-frame images are not supported.");
      } else if (["eXIf", "iCCP", "gAMA", "cHRM"].includes(chunk)) {
        drop(at, next);
      }
      at = next;
    }
  } else if (data[0] === 0xff && data[1] === 0xd8) {
    type = "image/jpeg";
    for (let at = 2; at + 4 <= data.length && data[at] === 0xff; ) {
      const marker = data[at + 1];
      if (marker === 0xff) {
        at += 1; // fill byte
        continue;
      }
      if (marker === 0xda) break; // compressed data follows
      const next = at + 2 + view.getUint16(at + 2);
      if (marker >= 0xc0 && marker <= 0xcf && ![0xc4, 0xc8, 0xcc].includes(marker) && at + 9 <= data.length) {
        height = view.getUint16(at + 5);
        width = view.getUint16(at + 7);
      } else if (
        (marker === 0xe1 && ascii(at + 4, 6) === "Exif\0\0") ||
        (marker === 0xe2 && ascii(at + 4, 12) === "ICC_PROFILE\0")
      ) {
        drop(at, next);
      }
      at = next;
    }
  } else {
    throw new Error("Unsupported image format. Please upload a JPG or PNG image.");
  }

  if (!width || !height) {
    throw new Error("Could not decode image: no dimensions found.");
  }
  if (width > MAX_SIDE || height > MAX_SIDE || width * height > MAX_PIXELS) {
    throw new Error(
      `Image dimensions exceed limit: ${width}x${height} (max ${MAX_SIDE}x${MAX_SIDE}, ${MAX_PIXELS} pixels).`
    );
  }
  parts.push(data.subarray(kept));
  return { type, width, height, parts };
}

/** Pillow's precompute_coeffs for the bilinear (triangle) filter. */
function coefficients(inSize: number) {
  const scale = inSize / SIZE;
  const support = Math.max(scale, 1);
  return Array.from({ length: SIZE }, (_, i) => {
    const center = (i + 0.5) * scale;
    const first = Math.max(Math.trunc(center - support + 0.5), 0);
    const end = Math.min(Math.trunc(center + support + 0.5), inSize);
    const weights = Array.from({ length: end - first }, (_, x) =>
      Math.max(0, 1 - Math.abs((x + first - center + 0.5) / support))
    );
    const total = weights.reduce((a, b) => a + b, 0);
    return {
      first,
      weights: Int32Array.from(weights, (w) => Math.trunc(0.5 + (w / total) * 2 ** PRECISION_BITS)),
    };
  });
}

const clip8 = (value: number) => Math.min(255, Math.max(0, value >> PRECISION_BITS));

/**
 * Pillow's antialiased bilinear resize to 224x224 RGB. `readRows` returns RGBA
 * rows so a large image never has to sit in one canvas.
 */
export function resizeToModel(
  width: number,
  height: number,
  readRows: (y: number, rows: number) => Uint8ClampedArray
): Uint8Array {
  const columns = coefficients(width);
  const horizontal = new Uint8Array(height * SIZE * 3);
  const half = 1 << (PRECISION_BITS - 1);

  for (let top = 0; top < height; top += 256) {
    const rows = Math.min(256, height - top);
    const rgba = readRows(top, rows);
    for (let y = 0; y < rows; y++) {
      for (let x = 0; x < SIZE; x++) {
        const { first, weights } = columns[x];
        let r = half, g = half, b = half;
        for (let k = 0, p = (y * width + first) * 4; k < weights.length; k++, p += 4) {
          r += rgba[p] * weights[k];
          g += rgba[p + 1] * weights[k];
          b += rgba[p + 2] * weights[k];
        }
        const out = ((top + y) * SIZE + x) * 3;
        horizontal[out] = clip8(r);
        horizontal[out + 1] = clip8(g);
        horizontal[out + 2] = clip8(b);
      }
    }
  }

  const lines = coefficients(height);
  const resized = new Uint8Array(SIZE * SIZE * 3);
  const stride = SIZE * 3;
  for (let y = 0; y < SIZE; y++) {
    const { first, weights } = lines[y];
    for (let x = 0; x < stride; x++) {
      let sum = half;
      for (let k = 0; k < weights.length; k++) {
        sum += horizontal[(first + k) * stride + x] * weights[k];
      }
      resized[y * stride + x] = clip8(sum);
    }
  }
  return resized;
}

/** ToTensor + Normalize, rounded to float32 at each step as torch does. */
export function toTensorData(rgb: Uint8Array): Float32Array {
  const out = new Float32Array(3 * SIZE * SIZE);
  for (let c = 0; c < 3; c++) {
    for (let i = 0; i < SIZE * SIZE; i++) {
      const unit = Math.fround(rgb[i * 3 + c] / 255);
      out[c * SIZE * SIZE + i] = Math.fround(unit - MEAN[c]) / STD[c];
    }
  }
  return out;
}

/** Decode a File and return the 1x3x224x224 model input. */
export async function preprocess(file: File): Promise<Float32Array> {
  const invalid = fileError(file);
  if (invalid) throw new Error(invalid);
  const { type, width, height, parts } = inspectImage(new Uint8Array(await file.arrayBuffer()));

  let bitmap: ImageBitmap;
  try {
    // shortcut: canvas premultiplies alpha, so see-through pixels can differ
    // from PIL; read pixels through WebGL if transparent uploads ever matter.
    bitmap = await createImageBitmap(new Blob(parts, { type }), {
      premultiplyAlpha: "none",
      colorSpaceConversion: "none",
    });
  } catch {
    throw new Error("Could not decode image. The file may be damaged.");
  }

  try {
    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = Math.min(256, height);
    const context = canvas.getContext("2d", { willReadFrequently: true });
    if (!context) throw new Error("This browser cannot read an image of this size.");
    const rgb = resizeToModel(width, height, (y, rows) => {
      context.clearRect(0, 0, width, rows);
      context.drawImage(bitmap, 0, y, width, rows, 0, 0, width, rows);
      return context.getImageData(0, 0, width, rows).data;
    });
    return toTensorData(rgb);
  } finally {
    bitmap.close();
  }
}
