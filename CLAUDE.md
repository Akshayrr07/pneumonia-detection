# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

Python is 3.11 only. Keep two separate environments: the hosted backend (`backend/requirements.txt`, no torch or numpy) and research (`requirements-research.txt`, also what root `requirements.txt` pulls in).

```bash
# Run the API (from the repo root; the app does not read .env itself)
uv venv --python 3.11 .venv-backend
uv pip install --python .venv-backend/bin/python -r backend/requirements.txt
HF_BINARY_MODEL_ID=... HF_SUBTYPE_MODEL_ID=... PYTHONPATH=. \
  .venv-backend/bin/uvicorn backend.app:app --port 8000 --reload
```

Tests need more than the backend set. This mirrors `.github/workflows/ci.yml` (the CPU index flags are for CI's Linux runner):

```bash
uv pip install --python .venv-backend/bin/python --index-url https://download.pytorch.org/whl/cpu \
  --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match \
  -r backend/requirements-explainability.txt
uv pip install --python .venv-backend/bin/python pytest "pandas>=2.1,<3" "scikit-learn>=1.3,<1.6" "tqdm>=4.66,<5"

source .venv-backend/bin/activate
export PYTHONPATH=. HF_BINARY_MODEL_ID=test/binary HF_SUBTYPE_MODEL_ID=test/subtype
python -m pytest tests/ backend/test_inference_reliability.py -q
python -m pytest tests/test_transforms.py -k <name>   # single test
python backend/test_phase4.py && python backend/test_phase7.py   # plain scripts, not pytest
# CI skips these two; run them when touching uploads, CORS or readiness:
python -m pytest backend/test_image_upload_hardening.py backend/test_readiness_cors.py -q
```

Lint and typecheck have config (`ruff.toml`, `mypy.ini`) but no CI step and are not clean: `ruff check .` reports 13 errors, and `mypy --config-file mypy.ini` (covers `backend/app.py` and `src/inference` only) reports 10, all in `src/inference/explainability.py`. Compare against that baseline.

Frontend (in `frontend/`): `npm ci`, `npm run dev`, `npm run lint` (zero warnings allowed), `npm run typecheck`, `npm run build` (static export), `npm run test:api` (API client only). `app/page.source.test.mjs` is in no npm script or workflow; run it with `node --test app/page.source.test.mjs` after editing `app/page.tsx`. Read `frontend/AGENTS.md` before writing Next.js code.

## Architecture

**Serving path:** `frontend/app/lib/api.ts` → `POST /predict` in `backend/app.py` → `src/inference/hierarchical_pipeline.py` → `huggingface_adapter.py`. Two hosted models: binary (Normal/Pneumonia), then subtype (Bacterial/Viral) only if pneumonia. The subtype can also be `Uncertain Pneumonia Subtype`.

- Predictions run in a bounded thread pool behind a capacity/rate guard (`backend/inference_reliability.py`) with a total route deadline. A timed-out request keeps its capacity slot until the worker thread actually returns.
- Error mapping is deliberate: 503 pipeline missing or at capacity, 504 deadline or provider timeout, 502 any other provider failure, with raw upstream bodies never returned. Malformed, unknown or missing provider labels are errors, not defaults.
- `/live` is process liveness, `/ready` is 503 until the pipeline is configured (it does not ping Hugging Face), `/health` is always 200 with a `pipeline_ready` flag. Docker and compose healthchecks use `/ready`; CI's image smoke test uses `/health`.
- Missing model IDs do not stop startup: the app boots and `/predict` returns 503.

**Training is a separate world.** `main.py` trains three-class models into `saved_models/`; `evaluate.py` ensembles them. It does not produce the binary and subtype models that serving calls. Those experiments are in `experiments/research_scripts/`, which do not save weights, so no code here reproduces or uploads the hosted models. `src/` must not depend on `experiments/`.

**Grad-CAM** is optional: it runs on a local three-class checkpoint (`LOCAL_MODEL_PATH`), separate from the hosted models that made the prediction. It is lazily imported because the production image lacks numpy/torch, so `src/inference/gradcam_classes.py` must stay dependency-free. Every failure is swallowed and yields `heatmap_b64: null`.

## Traps

- **Class index order is a contract** in `src/inference/checkpoint.py`, duplicated in `gradcam_classes.py` and the label maps in `huggingface_adapter.py`. Change them together.
- **`Trainer` writes two files:** `<name>.pt` (inference weights, what the trusted loader reads) and `<name>.resume.pt` (optimizer/scheduler/scaler state, which it rejects). Do not merge them.
- `<name>.pt` carries metadata only when the run metadata declares `task`, `num_classes` and `class_index_to_label` (`main.py` does). Grad-CAM requires it and rejects a bare state dict.
- Split CSV and `master_registry.csv` paths are relative to `data/raw_datasets/` with forward slashes. `duplicates_removed.csv` still has Windows paths; nothing reads them.
- The committed splits do **not** match what `create_stratified_splits.py` produces from the committed registry, so rerunning it changes which images are in each split.
- `--dataset-root` on the evaluators is only written to the report; images always load from `data/raw_datasets/`.
- Splits are grouped by patient (`src/data/splitting.py`); keep it that way to avoid leakage.
- `NEXT_PUBLIC_*` values are inlined at build time; changing the backend URL needs a rebuild. The client timeout defaults to 60s, shorter than the server's 65s deadline.
- **PRs merge themselves:** a non-draft, same-repo PR into `main` is auto-squash-merged once the four required checks pass. Those check names are hardcoded in `auto-merge.yml` and `configure-branch-protection.yml`; renaming a CI job means updating both.
- Raw images, checkpoints and model repos are not in the repo, dataset provenance is unresolved, and this is not a medical device.
