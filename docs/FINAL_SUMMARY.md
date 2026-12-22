# Final Project Summary

## What this project is

A research-to-application system for detecting pneumonia from chest X-ray images, with dataset construction, multi-model research, hierarchical inference design, a FastAPI backend (with Grad-CAM) that the site does not use, a Next.js frontend that runs the models in the browser, and containerized deployment artifacts.

The repository contains two application layers:

- **Site:** a Next.js static export for Cloudflare Pages that runs both models in the browser. It is live at <https://pneumonia-detection-4jf.pages.dev>; `https://pneumonia-detection-8fz.pages.dev` is an earlier deployment outside this Cloudflare account.
- **Backend:** FastAPI, containerized with Docker; kept but not used by the site.

## What it does

A user chooses a chest X-ray (JPEG or PNG) in the web page. The browser validates and preprocesses it as the Python code does, and runs a two-stage hierarchical inference; the image is never uploaded:

1. **Stage 1 — Normal vs Pneumonia.** A binary classifier decides whether the image shows signs of pneumonia. This is the strongest part of the system (shipped model: 97.40% on 884 test images).
2. **Stage 2 — Bacterial vs Viral.** Only if pneumonia is detected does the system classify the subtype. This is harder (shipped model: 77.12%, wrong in about 1 of 4 pneumonia cases).

The result contains the primary prediction, confidence, optional subtype, per-class probabilities, model-level outputs, and a medical disclaimer.

## Safety, privacy, and medical use

- Do not upload real patient data or identifiable chest X-rays to the public demo. The site keeps images on the device; the backend, if run, sends them to a model provider that may log them.
- Keep `HF_TOKEN` and other credentials server-side. Everything in the static build is public.
- This is an educational and research system, not a medical device or diagnostic service. It has not been clinically validated or cleared for diagnosis, treatment, triage, or other clinical decisions. A qualified healthcare professional must review the original image and clinical context.

## Why hierarchical

The research phase evaluated multiple CNN families (Custom CNN, MobileNetV2, EfficientNet-B0, ResNet18, DenseNet121) on direct three-class classification. The best three-class accuracy was 74–77%, with the viral class being the hardest to separate.

Splitting the problem into a binary pneumonia-detection stage followed by a subtype stage matches the observed strengths of the models and produces a cleaner production inference flow. The binary model does what it does well; the subtype model only has to separate two classes in the cases where it actually runs.

## How it is built

### Dataset

The checked-in, deduplicated `data/metadata/master_registry.csv` contains **5,891 records from two current source labels** (`dataset_1` and `dataset_2`). The historical `duplicates_removed.csv` log also contains `dataset_3` records, but that source is not in the current registry. All 5,891 of 5,891 registry images match, by SHA-256, a file in [tolgadincer/labeled-chest-xray-images](https://www.kaggle.com/datasets/tolgadincer/labeled-chest-xray-images) (5,827 of them, judged by file name) or [paultimothymooney/chest-xray-pneumonia](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) (the other 64). Both republish Kermany, Zhang and Goldbaum, [Mendeley Data rscbjbr9sj](https://data.mendeley.com/datasets/rscbjbr9sj/3), licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/): chest X-rays of children aged one to five from Guangzhou. Exact duplicates were removed and images are resized for the models.

The normalized class set is:

- Normal
- Bacterial Pneumonia
- Viral Pneumonia

The data was split **70% training / 15% validation / 15% testing**, stratified by encoded label, with leakage checks to confirm no image appears in more than one split.

### Models

The research evaluated:

- Custom lightweight CNN
- MobileNetV2
- EfficientNet-B0
- ResNet18
- DenseNet121 (code in the modular `src/models/` layout)

Ensemble utilities (soft voting, weighted voting) exist in `experiments/` as research tools.

### Inference design layer

A reusable inference layer under `src/inference/` abstracts the model provider:

- `settings.py` — environment-based inference configuration.
- `huggingface_adapter.py` — Hugging Face Inference API client.
- `hierarchical_pipeline.py` — two-stage orchestration with threshold logic.
- `schemas.py` — stable dataclasses for predictions and responses.
- `explainability.py` — Grad-CAM module (local-only, gated behind `LOCAL_MODEL_PATH`).

### Backend (not used by the site)

A FastAPI application in `backend/app.py` with:

- `GET /health` — availability and pipeline readiness.
- `POST /predict` — image upload and hierarchical prediction.
- Image validation (type, size, decodability).
- CORS support.
- Lazy explainability import (numpy/torch only loaded when a local checkpoint is configured).

### Frontend

A Next.js application with:

- Image selection and preview.
- In-browser inference (ONNX Runtime Web).
- Model loading and error states.
- Result card with prediction, confidence, and probabilities.
- Subtype shown only when pneumonia is detected.
- Medical disclaimer and limitation notice.
- Static export for Cloudflare Pages hosting.

### Deployment

- **Frontend:** Cloudflare Pages static export at <https://pneumonia-detection-4jf.pages.dev>; see `DEPLOYMENT.md`.
- **Backend:** Docker image (`python:3.11-slim`), healthcheck on `/health`, env-var-driven configuration, `docker-compose.yml` for local orchestration.
- **Env vars:** documented in `.env.example` at the repository root.

## Key design decisions

1. **Hierarchical over single three-class model.** The data showed the binary task was much stronger than the three-class task. The architecture follows the data rather than forcing one model to do everything.

2. **Hosted models over bundled checkpoints.** The backend calls the Hugging Face Inference API rather than loading large `.pt` files in the container. This keeps the Docker image smaller, separates model lifecycle from app deployment, and avoids bundling datasets or weights in the repository.

3. **Grad-CAM is local-only and gated.** The hosted HF path is a black-box HTTP endpoint with no activations or gradients. Grad-CAM runs only against a locally loaded checkpoint when `LOCAL_MODEL_PATH` is set. Without a checkpoint, `heatmap_b64` is `null` and the system degrades gracefully.

4. **Inference in the browser.** The static export is free to serve on Cloudflare Pages and needs no server. The backend stays containerized for API use.

5. **No application-level image storage or audit log.** The backend is stateless and does not persist uploads or predictions in its own request flow. Deployed infrastructure may still log requests; this design choice is not a complete privacy guarantee and means there is no application feedback loop or audit trail.

## Shipped model results

| Shipped model (884 test images) | Accuracy | Sensitivity | Specificity |
|---|---|---|---|
| Normal vs Pneumonia | 97.40% | 98.90% | 93.50% |
| Bacterial vs Viral (positive = viral) | 77.12% | 77.93% | 76.68% |
| Both stages, three classes | 81.11% | | |

The subtype is wrong in about 1 of 4 pneumonia cases. The models were tested only on images from the same sources as training.

## Earlier research results (accuracy only)

These are from earlier experiments, not the shipped models:

- **Binary (Normal vs Pneumonia):** 93.78%
- **Subtype (Bacterial vs Viral):** ~75.67%
- **Direct three-class:** 74–77%

Precision, recall, F1, ROC/AUC, sensitivity, and specificity have not been computed and surfaced in this repository — accuracy is what the research summary documents. The limitations document explains why this matters and what would be needed to add it.

## What is not shipped

- **Trained checkpoints.** No `.pt` files are in the repository. The site needs the two ONNX exports; Grad-CAM needs a local checkpoint.
- **Raw datasets and model files.** Not in the repository; sources are listed in the README.
- **Clinical validation.** This is an educational and research system. It is not certified, validated for clinical use, or a medical device.

## What is documented

- `docs/ARCHITECTURE.md` — system architecture and repository boundaries.
- `docs/RESEARCH_SUMMARY.md` — dataset, split, model families, results.
- `docs/DEMO.md` — run instructions, curl examples, env var reference, troubleshooting.
- `docs/LIMITATIONS.md` — honest limitations and future scope.
- `docs/architecture-diagram.html` — visual system architecture (open in the desktop preview pane).
- `docs/workflow-diagram.html` — visual inference workflow (open in the desktop preview pane).
- `docs/DEPLOYMENT.md` — deployment design.
- `docs/PROJECT_PROGRESS.md` — phase-by-phase progress.
- `.env.example` — complete deployment env var reference.

## Repository structure

```
backend/            FastAPI API application
configs/            example training/inference configs
docs/               project documentation + diagrams
experiments/        historical research scripts
frontend/           Next.js web app
src/                reusable ML code (data, models, inference)
data/               split CSVs + README (raw datasets not included)
app/                (optional) Streamlit demo app using the pipeline
```

## How to finish in production

1. Train both models and export them (`main.py --task ...`, ending with `export`).
2. Review `metrics.json`, then approve the model hashes in `frontend/models.sha256`.
3. Build, check and deploy as in `DEPLOYMENT.md`.
4. Add model cards, compute sensitivity/specificity, and tune thresholds before any clinical-adjacent use.

## Status

The repository includes research, inference design, backend, frontend, explainability, deployment artifacts, documentation, diagrams, demo instructions, and a written limitations/future-scope section. Screenshots are intentionally not included. Clinical validation and a production-ready medical-use posture remain unfinished; see `docs/LIMITATIONS.md` and `docs/PROJECT_PROGRESS.md`.
