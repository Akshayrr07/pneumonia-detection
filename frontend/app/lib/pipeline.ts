/** Port of src/inference/hierarchical_pipeline.py; thresholds are its defaults. */
import type { ModelPrediction, PredictResponse } from "./types";

const PNEUMONIA_THRESHOLD = 0.5;
const SUBTYPE_THRESHOLD = 0.5;
// Class index order is the contract in src/inference/checkpoint.py.
const BINARY_LABELS = ["Normal", "Pneumonia"] as const;
const SUBTYPE_LABELS = ["Bacterial Pneumonia", "Viral Pneumonia"] as const;
export const DISCLAIMER =
  "This result is for educational support only and is not a medical diagnosis. " +
  "A qualified medical professional should review any abnormal finding.";

function classify(logits: ArrayLike<number>, labels: readonly string[]): ModelPrediction {
  if (logits.length !== 2 || !Number.isFinite(logits[0]) || !Number.isFinite(logits[1])) {
    throw new Error("The model returned an invalid output.");
  }
  const top = Math.max(logits[0], logits[1]);
  const exp = [Math.exp(logits[0] - top), Math.exp(logits[1] - top)];
  const scores = exp.map((value) => value / (exp[0] + exp[1]));
  const best = scores[1] > scores[0] ? 1 : 0;
  return {
    label: labels[best],
    confidence: scores[best],
    probabilities: { [labels[0]]: scores[0], [labels[1]]: scores[1] },
  };
}

/** `runSubtype` is called only when the binary model says pneumonia. */
export async function diagnose(
  binaryLogits: ArrayLike<number>,
  runSubtype: () => Promise<ArrayLike<number>>
): Promise<PredictResponse> {
  const binary = classify(binaryLogits, BINARY_LABELS);
  const pneumonia = binary.probabilities.Pneumonia;
  const base = { disclaimer: DISCLAIMER, heatmap_b64: null };

  if (!(pneumonia >= PNEUMONIA_THRESHOLD)) {
    return {
      ...base,
      primary_prediction: "Normal",
      primary_confidence: binary.probabilities.Normal,
      subtype_prediction: null,
      subtype_confidence: null,
      probabilities: { ...binary.probabilities },
      model_outputs: { binary },
    };
  }

  const subtype = classify(await runSubtype(), SUBTYPE_LABELS);
  const bacterial = subtype.probabilities["Bacterial Pneumonia"];
  const viral = subtype.probabilities["Viral Pneumonia"];
  const best = Math.max(bacterial, viral);
  return {
    ...base,
    primary_prediction: "Pneumonia",
    primary_confidence: pneumonia,
    subtype_prediction:
      best < SUBTYPE_THRESHOLD
        ? "Uncertain Pneumonia Subtype"
        : bacterial >= viral
          ? "Bacterial Pneumonia"
          : "Viral Pneumonia",
    subtype_confidence: best,
    probabilities: { ...binary.probabilities, ...subtype.probabilities },
    model_outputs: { binary, subtype },
  };
}
