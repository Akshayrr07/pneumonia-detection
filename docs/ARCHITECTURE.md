# Architecture

This project is organized as a research-to-production AI system for pneumonia detection from chest X-ray images.

## System Overview

```text
User
  |
  v
React / Next.js static frontend (Cloudflare Pages)
  |
  v
In the browser: image validation -> preprocessing -> two ONNX models -> result
```

The image never leaves the device. The code is in `frontend/app/lib/`.

The repository also keeps a Python backend API that does image validation, preprocessing, and calls a Hugging Face hosted model layer. The site does not use it; the backend and model-serving sections below describe that path.

## Repository Boundaries

```text
src/                         reusable ML code
experiments/research_scripts/ historical research scripts
backend/                     Python API application boundary
frontend/                    React or Next.js application boundary
configs/                     evaluation and inference configuration
docs/                        project documentation
```

The production path should use `src/` for reusable data, model, training, evaluation, and inference logic. The `experiments/` directory is preserved for research history and presentation context, but new production code should not depend on experiment scripts.

## Hierarchical Prediction Flow

The implemented inference pipeline is hierarchical:

```text
Input chest X-ray
        |
        v
Preprocessing
        |
        v
Stage 1 model: Normal vs Pneumonia
        |
        |-- Normal
        |     |
        |     v
        |   Return Normal prediction
        |
        |-- Pneumonia
              |
              v
      Stage 2 model: Bacterial vs Viral
              |
              v
      Return Pneumonia subtype prediction
```

This design matches the observed model behavior from experimentation. Normal-vs-pneumonia detection is significantly stronger than the direct three-class task, while bacterial-vs-viral classification remains more difficult and should be reported with appropriate confidence.

## Backend Responsibilities

The FastAPI backend provides:

- `/health` endpoint for availability checks
- `/predict` endpoint for chest X-ray upload
- file type and image validation
- preprocessing aligned with training transforms
- model-serving integration with Hugging Face
- hierarchical prediction orchestration
- confidence/probability formatting
- clear error messages
- medical-use disclaimer in responses

Example response shape:

```json
{
  "primary_prediction": "Pneumonia",
  "primary_confidence": 0.94,
  "subtype_prediction": "Bacterial Pneumonia",
  "subtype_confidence": 0.76,
  "probabilities": {
    "normal": 0.06,
    "pneumonia": 0.94,
    "bacterial": 0.76,
    "viral": 0.24
  },
  "disclaimer": "This result is for educational support only and is not a medical diagnosis."
}
```

## Model-Serving Layer

Model checkpoints are hosted and managed through Hugging Face in the deployment design. This keeps the application lightweight and separates model lifecycle management from the user-facing web app. Model repositories and credentials are deployment dependencies and are not shipped in this repository. Hosted model credentials remain server-side; the site does not call the backend or Hugging Face.

The serving layer is designed to support:

- versioned model checkpoints
- consistent preprocessing and postprocessing
- model metadata such as class labels, training date, metrics, and threshold settings
- optional explainability outputs through the local-model path

## Inference Design Layer

The repository includes a reusable inference layer under `src/inference/`:

```text
src/inference/settings.py              environment-based inference settings
src/inference/huggingface_adapter.py   Hugging Face image-classification client
src/inference/hierarchical_pipeline.py two-stage pneumonia prediction pipeline
src/inference/schemas.py               stable response dataclasses
```

The design keeps model-provider details behind an adapter. The backend should call `HierarchicalPneumoniaPipeline` and return its `to_dict()` response, rather than manually constructing prediction JSON in the route handler.

Required environment variables for hosted inference:

```text
HF_BINARY_MODEL_ID
HF_SUBTYPE_MODEL_ID
```

Optional environment variables:

```text
HF_TOKEN
HF_API_BASE_URL
PNEUMONIA_THRESHOLD
SUBTYPE_THRESHOLD
HF_REQUEST_TIMEOUT_SECONDS
UPLOAD_MAX_SIZE_MB
ALLOWED_ORIGINS
LOCAL_MODEL_PATH
LOCAL_MODEL_NAME
```

## Frontend Responsibilities

The frontend provides:

- upload component for chest X-ray images
- image preview
- loading and error states
- prediction result card
- confidence/probability display
- subtype result only when pneumonia is predicted
- disclaimer and limitation notice

The frontend is a Next.js static export hosted on Cloudflare Pages.

## Deployment Shape

```text
Cloudflare Pages
  |
  | serves the static frontend, ONNX Runtime WASM and both model files
  v
Visitor's browser (runs inference)
```

See `DEPLOYMENT.md`. Docker remains available to run the unused FastAPI backend.

## Security, Privacy, and Medical-Use Boundaries

- The site does not upload images. The FastAPI backend, if you run it, sends them to a model provider, which may log or retain them. Do not use real patient data or identifiable chest X-rays in a public demo.
- Keep `HF_TOKEN` and other secrets out of the repository and the frontend. Everything in the static build, including the model files, is public.
- The system is educational and research software, not a medical device. It has not been clinically validated or cleared for diagnosis, treatment, triage, or any other clinical decision.

## Future Extensions

- hosted-model explainability alternatives
- ROC/AUC, sensitivity, specificity reporting in the app
- ensemble inference endpoint
- model version selection for internal evaluation
- audit logging without storing patient images
- Dockerized local demo environment
