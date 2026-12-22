# Deployment Notes

The site is a static Next.js export on Cloudflare Pages. Both models run in the
visitor's browser with ONNX Runtime Web (CPU WASM, one thread). There is no
backend, no secret and no environment variable, and the X-ray never leaves the
device.

**Production:** <https://pneumonia-detection-4jf.pages.dev> (Pages project `pneumonia-detection`,
production branch `main`, direct upload, free plan; first deployed 2026-12-22).
`https://pneumonia-detection-8fz.pages.dev` is an earlier deployment outside this Cloudflare account;
do not deploy to it.

This is a research demo, not a medical device. The models were tested only on images
from the training sources; do not invite real patient images.

## What you need

- Node 22.
- The trained `binary.onnx` and `subtype.onnx` from `main.py --task export`
  (fp32, opset 17, `input` 1x3x224x224, `logits` 1x2), with its `SHA256SUMS`
  and `metrics.json`.
- The ID of the Cloudflare account that will own the site. Set it explicitly:
  with more than one account, Wrangler may otherwise pick or prompt.
- Cloudflare Pages Free is enough: 25 MiB per file, and static requests are free.

## Deploy

Run from `frontend/`.

```bash
# 1. Add the models. They are gitignored (*.onnx), so keep your own copies.
mkdir -p public/models
cp ../outputs/binary.onnx ../outputs/subtype.onnx public/models/

# 2. After reviewing metrics.json, approve these exact files: put their lines
#    in models.sha256 (replacing older ones) and commit that change.
grep '\.onnx$' ../outputs/SHA256SUMS

# 3. Build and check. Do not deploy if the check fails.
npm ci
npm run build
npm run check:deploy
```

`check:deploy` fails if a model is missing, is not listed in `models.sha256`
(a stand-in from untrained weights gives random diagnoses), or any file in `out/`
exceeds 25 MiB. A plain `npm run build` passes without models, so CI does too.

Before the first release, also compare the browser's probabilities with the
export's `fixtures/` for a few images (see [Browser and Python parity](#browser-and-python-parity)).

```bash
# 4. Sign in and pin the account.
npx wrangler login
npx wrangler whoami                 # lists account IDs
export CLOUDFLARE_ACCOUNT_ID=<account id>
npx wrangler pages project list
```

### Redeploy

The project exists. `pneumonia-detection` is also the name of the earlier project
in another account, so never run this without the account ID set to the account
that owns the production URL above.

```bash
npx wrangler pages deploy out --project-name pneumonia-detection --branch main --commit-dirty=true
```

Any other `--branch` value creates a preview instead of replacing production.
`--commit-dirty=true` only silences the warning about uncommitted files. Do not
connect the project to Git: a Git build has no models.

Creating a new project with Wrangler 4.136.3 needed
`npx wrangler pages project create <name> --production-branch main --force`;
without `--force` it tried to deploy a Worker instead and failed.

### Smoke test

Open the site and wait for **Models ready**. Analyze one Normal and one Pneumonia
image, and confirm in the browser's network tab that no request carries the
image. Repeat once on a phone.

## Rollback

In the dashboard: Workers & Pages > the project > Deployments > pick the last good
production deployment > **Rollback to this deployment**. Wrangler has no Pages
rollback command. The first deployment has nothing to roll back to. To rebuild an
older release, check out its commit, copy in the model files whose hashes its
`models.sha256` lists, and rerun the build, check and deploy steps.

## Browser and Python parity

`app/lib/image.ts` reproduces `src/data/transforms.py` on raw pixels, including
Pillow's antialiased bilinear resize, and ignores EXIF orientation and ICC colour profiles as PIL does.

- Synthetic PNG inputs matched Python exactly in Chromium and WebKit.
- Trained models, 66 real test JPEGs (6 fixtures and 60 picked by seed, 61
  greyscale and 5 RGB): Chromium inputs matched exactly and probabilities were
  within 7e-6. WebKit decodes JPEG differently: inputs differed by up to 3
  levels of 255 and probabilities by up to 0.053, with no changed decision. A
  borderline image can still be decided differently in Safari.
- ICC colour profiles are stripped before decoding, as PIL ignores them. Without
  this, WebKit differed by 20 levels on 19 of the 66 images.
- Transparent PNGs, 16-bit PNGs and CMYK JPEGs were not compared and may differ.

The upload limits are the backend's: JPEG or PNG, 10 MB, 8192 x 8192, 40 million
pixels, one frame.

## Limits

- The first visit downloads about 34 MiB, about 22 MiB compressed.
- The model files are publicly downloadable.
- No Grad-CAM heatmap.

## Unused alternative: container backend

The FastAPI backend (`backend/`, `Dockerfile`, `docker compose up --build`) still
runs locally but the site does not call it. It only calls Hugging Face hosted
models, and `hf-inference` does not serve newly uploaded custom checkpoints, so it
cannot serve the models above. See `backend/README.md`.

## Dependency and installation policy

- Supported Python runtime: **3.11.x** (also declared in `pyproject.toml`).
- The production API depends only on the lightweight hosted-inference set in
  `backend/requirements.in`; its resolved metadata is in
  `backend/constraints.txt`.
- Training, evaluation, dataset preparation, and the legacy research app use
  the separate `requirements-research.in` / `requirements-research.lock` pair.
- Grad-CAM is optional and is not required for the hosted backend. Install
  `backend/requirements-explainability.in` (and its lock metadata) only when a
  local checkpoint path is configured.
- Portable requirements never use CUDA-local version suffixes such as
  `torch==2.0.1+cu117`. For CUDA, select a supported wheel backend explicitly:

  ```bash
  uv pip install --torch-backend=cu124 -r requirements-research.in
  ```

  The exact backend must match the host driver/runtime. The default install is
  the portable published-wheel path; use the CPU backend when CUDA is not
  required.
- Regenerate metadata rather than hand-editing locks:

  ```bash
  uv pip compile backend/requirements.in --python-version 3.11 --universal \
    --output-file backend/constraints.txt --no-annotate
  uv pip compile requirements-research.in --python-version 3.11 --universal \
    --output-file requirements-research.lock --no-annotate
  ```

Platform-specific lock output may include CUDA dependencies when resolving for
a Linux target. Review the generated lock for the deployment platform before
using it in an image or worker.

## References

- Cloudflare Pages limits: https://developers.cloudflare.com/pages/platform/limits/
- Direct upload: https://developers.cloudflare.com/pages/get-started/direct-upload/
- Rollbacks: https://developers.cloudflare.com/pages/configuration/rollbacks/
- ONNX Runtime Web: https://onnxruntime.ai/docs/tutorials/web/
