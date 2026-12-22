# Demo & Run Instructions

This document describes how to run the Pneumonia Detection system.

## Quick start

### Option A — Run the site locally

The site runs both models in the browser; no backend is needed. Copy the trained
`binary.onnx` and `subtype.onnx` into `frontend/public/models/`, then:

```bash
cd frontend
npm ci
npm run build
cd out
python3 -m http.server 3000
```

Open `http://localhost:3000`, wait for **Models ready**, choose a chest X-ray
(JPEG or PNG, ≤ 10 MB) and view the result card. The image is not uploaded.
Without the model files the page reports that they are missing.

### Option B — Run the FastAPI backend with Docker

The backend is kept for API use. The site does not call it.

```bash
# Build the image
docker build -t pneumonia-api:latest .

# Run with env vars
docker run --rm -p 8000:8000 \
  -e HF_BINARY_MODEL_ID=<huggingface-model-id> \
  -e HF_SUBTYPE_MODEL_ID=<huggingface-model-id> \
  -e HF_TOKEN=<your-huggingface-token> \
  pneumonia-api:latest
```

Or use docker-compose:

```bash
# Copy .env.example to .env and fill in real values
cp .env.example .env
# edit .env with real HF model ids and token

docker compose up --build
```

The backend is then available at `http://localhost:8000`.

### Option C — Use the published frontend

The site is live at <https://pneumonia-detection-4jf.pages.dev>
(educational demo, not a medical device; see `DEPLOYMENT.md`). `https://pneumonia-detection-8fz.pages.dev`
is an earlier deployment outside this Cloudflare account.

## API demo with curl

**Health check:**

```bash
curl http://localhost:8000/health
```

Expected:

```json
{"status": "ok", "pipeline_ready": true}
```

**Prediction:**

```bash
curl -X POST http://localhost:8000/predict \
  -F "file=@/path/to/chest_xray.png"
```

Expected (when pneumonia is detected):

```json
{
  "primary_prediction": "Pneumonia",
  "primary_confidence": 0.93,
  "subtype_prediction": "Bacterial Pneumonia",
  "subtype_confidence": 0.76,
  "probabilities": {
    "Normal": 0.07,
    "Pneumonia": 0.93,
    "Bacterial Pneumonia": 0.76,
    "Viral Pneumonia": 0.24
  },
  "model_outputs": { ... },
  "disclaimer": "This result is for educational support only and is not a medical diagnosis. A qualified medical professional should review any abnormal finding."
}
```

When no pneumonia is detected, `subtype_prediction` and `subtype_confidence` are `null`.

## Backend environment variables

The site needs none. See `.env.example` at the repository root for the complete reference. The critical ones are:

| Variable | Required | Purpose |
|---|---|---|
| `HF_BINARY_MODEL_ID` | Yes (for hosted path) | Hugging Face model id for Normal-vs-Pneumonia |
| `HF_SUBTYPE_MODEL_ID` | Yes (for hosted path) | Hugging Face model id for Bacterial-vs-Viral |
| `HF_TOKEN` | Yes | HF token; the router answers 401 without one |
| `HF_API_BASE_URL` | No | Default: `https://router.huggingface.co/hf-inference/models` |
| `PNEUMONIA_THRESHOLD` | No | Default: `0.5` |
| `SUBTYPE_THRESHOLD` | No | Default: `0.5` |
| `HF_REQUEST_TIMEOUT_SECONDS` | No | Default: `60` |
| `UPLOAD_MAX_SIZE_MB` | No | Default: `10` |
| `ALLOWED_ORIGINS` | No | CORS origins; unset = permissive for local dev |
| `LOCAL_MODEL_PATH` | No | Path to a local checkpoint for Grad-CAM |
| `LOCAL_MODEL_NAME` | No | Model architecture name for Grad-CAM (`resnet`, `mobilenet`, etc.) |

## Safety and medical-use notice

Do not use the demo with real patient data or identifiable medical images. The site keeps the image on your device; images sent to the backend may be processed or logged by its host and the model provider. This project is educational and research software, not a medical device, diagnosis, treatment recommendation, or triage tool. A qualified healthcare professional must review the original image and clinical context.

## Frontend development

The frontend lives in `frontend/` and is a Next.js app. To run it in development mode:

```bash
cd frontend
npm install
npm run dev
```

The dev server runs on `http://localhost:3000` with hot reload.

**Note:** the development server is not the same as the static export used for Cloudflare Pages. The static export is produced with `npm run build` when `next.config.ts` has `output: "export"`. The development server does server-side rendering and API routes that the static export does not include.

## Reproducing the research results

The research results (93.78% binary accuracy, 75.67% subtype accuracy, 74–77% three-class accuracy) were produced by scripts under `experiments/research_scripts/`. Those scripts are preserved as research history and require:

- The original raw datasets, which are not included in this repository.
- Trained `.pt` checkpoints, which are not included in this repository.

See `experiments/README.md` for how to run the legacy research scripts if you have the raw data and want to reproduce the experiments.

## Troubleshooting

**`pipeline_ready: false` on `/health`** — usually missing or invalid `HF_BINARY_MODEL_ID` / `HF_SUBTYPE_MODEL_ID`, or a network issue reaching the Hugging Face Inference API.

**Models unavailable on the site** — `binary.onnx` or `subtype.onnx` was not in `frontend/public/models/` at build time.

**CORS errors in the browser** — set `ALLOWED_ORIGINS` on the backend to include the frontend origin, or leave it unset for permissive local development.

**Grad-CAM not showing** — `LOCAL_MODEL_PATH` is not set or does not point to a valid checkpoint. This applies to the backend API only; the site has no heatmap.
