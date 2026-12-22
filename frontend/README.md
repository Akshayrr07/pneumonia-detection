# Pneumonia Detection — Web Frontend

Next.js web application for the Pneumonia Detection system. This is the user-facing interface for uploading chest X-rays and viewing hierarchical predictions.

**Live site:** <https://pneumonia-detection-4jf.pages.dev> (educational demo, not a medical device). `https://pneumonia-detection-8fz.pages.dev` is an earlier deployment outside this Cloudflare account; see `docs/DEPLOYMENT.md`.

## What it does

- Upload a chest X-ray (JPEG or PNG, up to 10 MB).
- Preview the uploaded image.
- Analyze it **in the browser** (the image is never uploaded) and view the result:
  - Primary prediction (Normal or Pneumonia).
  - Confidence score.
  - Subtype (Bacterial or Viral Pneumonia) — shown only when pneumonia is detected.
  - Per-class probability breakdown.
  - Medical disclaimer and limitation notice.

## Tech stack

- **Framework:** Next.js 16, TypeScript, App Router.
- **Hosting:** Cloudflare Pages static export (`output: "export"` in `next.config.ts`).
- **Styling:** plain CSS (no Tailwind).
- **Inference:** `onnxruntime-web` (CPU WASM, one thread). `app/lib/inference.ts` loads the models, `image.ts` reproduces the Python preprocessing and `pipeline.ts` the two-stage hierarchy. There is no backend and there are no environment variables.

## Models

Put the trained `binary.onnx` and `subtype.onnx` in `public/models/` (gitignored by the root `*.onnx` rule). `npm run build` passes without them; `npm run check:deploy` fails unless both are in `out/` and listed in `models.sha256`, and no file exceeds 25 MiB. `dev` and `build` copy the runtime WASM from `node_modules` into `public/ort/`.

## Development

From the `frontend/` directory:

```bash
npm install
npm run dev
```

Open `http://localhost:3000`. The dev server does server-side rendering and is not the same as the static export used for production.

## Static export (production build)

The production build is a static export for Cloudflare Pages:

```bash
npm run build
```

This produces a static site in `out/` with pages for `/`, `/research`, and the 404 fallback. The Cloudflare Pages deployment uploads the contents of `out/`.

`next.config.ts` is configured for this:

```ts
output: "export",
trailingSlash: true,
images: { unoptimized: true },
```

Images are left unoptimized because Cloudflare Pages serves the exported files directly and does not run the Next.js image optimization pipeline.

## Tests

`npm run test:api` (the name CI calls) tests the upload checks, the resize and the hierarchy on Node's built-in test runner, with no browser or models. `node --test app/page.source.test.mjs` checks the page source.

## Pages

- **Homepage (`/`)** — model download status, upload UI, result card, disclaimer.
- **Research page (`/research`)** — dataset summary, split strategy, model families, and research results (accuracy only, sourced from `docs/RESEARCH_SUMMARY.md`).

## Relationship to the rest of the system

- The Python backend (`backend/README.md`) is not used by this site.
- The full system is summarized in `docs/FINAL_SUMMARY.md`.
- Deployment is in `docs/DEPLOYMENT.md`.

## Notes

- The research page reports accuracy numbers from the research phase. They do not describe the models this site runs unless those are the same checkpoints.
- There is no Grad-CAM heatmap: it needs the Python backend.

## Safety and privacy

- The image stays on the device, but this is still a demo: avoid patient-identifiable X-rays.
- The model files are publicly downloadable.
- This is an educational and research system, not a medical device or diagnostic service. Do not use its output as the sole basis for clinical decisions; a qualified healthcare professional must review the original image and clinical context.
