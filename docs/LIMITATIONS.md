# Limitations & Future Scope

## Current Limitations

### 1. Not a medical device

This system is an educational and research tool. It does not provide a medical diagnosis and should never be used as the sole basis for clinical decisions. The included disclaimer in every prediction response makes this explicit, but it is worth stating directly: no regulatory clearance (FDA, CE, etc.) has been obtained, and the system has not been validated for clinical use.

### 2. Model performance is imperfect, especially for subtypes

The system is hierarchical by design because the data supports it that way:

| Shipped model (884 test images) | Accuracy | Sensitivity | Specificity |
|---|---|---|---|
| Normal vs Pneumonia | 97.40% | 98.90% | 93.50% |
| Bacterial vs Viral (positive = viral) | 77.12% | 77.93% | 76.68% |
| Both stages, three classes | 81.11% | | |

The subtype is wrong in about 1 of 4 pneumonia cases. The models were tested only on images from the same sources as training.

Earlier research reported 93.78% binary, 75.67% subtype and 74–77% three-class accuracy with a different split and protocol.

A user looking at a "Bacterial Pneumonia" prediction with 0.55 confidence should not treat that the same as one at 0.90 confidence. The probabilities are exposed so a human can calibrate.

### 3. The quality of the deployed model matters

The site runs whatever two ONNX files were deployed with it. If they are not the checkpoints that produced the research metrics, the live accuracy will differ from what is advertised on the research page.

The research page shows the shipped models' test results. Older figures (93.78%, 75.67%) are from earlier research and do not describe these models.

### 4. Dataset scope is limited

All 5,891 of 5,891 registry images match, by SHA-256, a file in [tolgadincer/labeled-chest-xray-images](https://www.kaggle.com/datasets/tolgadincer/labeled-chest-xray-images) (5,827 of them, judged by file name) or [paultimothymooney/chest-xray-pneumonia](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) (the other 64). Both republish Kermany, Zhang and Goldbaum, [Mendeley Data rscbjbr9sj](https://data.mendeley.com/datasets/rscbjbr9sj/3), licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/): chest X-rays of children aged one to five from Guangzhou. Exact duplicates were removed and images are resized for the models.

That is one paediatric collection with no external validation. Performance on adults, other hospitals or other machines is unknown.

### 5. Image input assumptions

The preprocessing expects a chest X-ray in JPEG or PNG form. Extremely unusual image orientations, non-standard resolutions, or images that are not true chest X-rays will still be processed but the result may not be meaningful. The site validates file type, extension, size, dimensions, and decodability — but it cannot validate that the image is, in fact, a chest X-ray of a human.

### 6. No persistent storage or audit log

The site never uploads images and stores no predictions or user information. This is a deliberate privacy choice, but it also means:

- There is no audit trail for predictions.
- There is no way to review a previous result.
- There is no feedback loop from clinical outcomes to model improvement.

The unused FastAPI backend also stores nothing, but its host and model provider may retain images sent to it. Do not use the public demo with real patient data without an approved privacy, security, consent, retention, and access-control review.

### 7. Explainability is gated behind a local checkpoint

Grad-CAM is implemented (`src/inference/explainability.py`) and wired into the backend (not used by the site, which has no heatmap), but it only runs when `LOCAL_MODEL_PATH` points to a real checkpoint file. Without a checkpoint, `heatmap_b64` is always `null`.

Hugging Face Inference API is a black-box HTTP endpoint — it returns labels and scores but not internal activations or gradients, so Grad-CAM cannot run on the hosted path.

### 8. Deployment environment specifics

- **Site** is a static export for Cloudflare Pages that runs inference in the browser. The first visit downloads about 34 MiB, speed depends on the visitor's device, and the model files are public. Safari decodes JPEG differently from Python (see `DEPLOYMENT.md`).
- **Backend** is containerized with Docker. The Dockerfile is known to work on this machine. It has not been tested on a different host OS or a different cloud container runtime. The healthcheck, env var injection, and CORS config should all be re-verified when deploying to a new environment.
- **Docker build size (~320 MB)** is acceptable for a Python ML service but could be reduced with a multi-arch or distroless runtime if image size becomes a deployment constraint.

## Future Scope

### Near-term (next iteration)

1. **Deploy the site** — the trained ONNX files are checked in Chromium and WebKit; check real Safari and phones.

2. **Threshold tuning** — the current 0.50 thresholds were chosen as reasonable defaults. A proper threshold search on the validation set (maximizing sensitivity for the binary task, or balancing precision/recall for the subtype task) would produce more defensible operating points and should be documented per-model.

3. **Calibration** — the confidence numbers returned by the models may not be calibrated probabilities. A calibration layer (temperature scaling or Platt scaling on validation outputs) would make the confidence values more trustworthy.

4. **ROC/AUC, sensitivity, specificity** — the research page reports accuracy. For a medical-adjacent tool, sensitivity (true positive rate for pneumonia) and specificity (true negative rate) are more relevant and should be computed from the held-out test set and surfaced somewhere in the documentation.

5. **Model cards** — each deployed model should have a model card describing training data, metrics, known failure modes, and intended use. This is currently absent.

### Medium-term

6. **Better subtype model** — the 77.12% subtype accuracy is the clearest room-for-improvement signal. Options: more/better data for the bacterial-vs-viral distinction, pretrained chest X-ray models fine-tuned on this task, or an external validation set to confirm the result is not overfit to this particular Kaggle corpus.

7. **Ensemble in production** — the repository has soft-voting and weighted-voting ensemble utilities in `experiments/`. With multiple checkpoints available, an ensemble endpoint could improve robustness. The current production contract (`HierarchicalPrediction`) already supports this without changing the API shape.

8. **Image-level explainability in the hosted path** — the ONNX models in the browser return only logits, so Grad-CAM would need extra model outputs or a saliency approximation.

9. **Audit log (privacy-preserving)** — a log of prediction timestamps, model versions, and coarse result categories (not the images themselves) would support monitoring and drift detection without storing patient data.

10. **Input sanity checks** — at minimum: verify the uploaded image is plausibly a chest X-ray (aspect ratio, file size distribution, basic content heuristics) before running inference, and return a clearer warning when it is not.

### Long-term

11. **Clinical validation** — any move toward real clinical use would require a proper validation study on an independent dataset, with Institutional Review Board (IRB) approval where applicable, and regulatory review.

12. **Continuous monitoring** — track prediction distributions, latency, error rates, and model version over time. Alert on distribution shift or sudden degradation.

13. **Multi-view and demographic handling** — extend the dataset and evaluation to characterize and, if possible, improve performance across different view positions and demographic groups.
