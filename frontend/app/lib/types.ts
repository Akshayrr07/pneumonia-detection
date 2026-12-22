export interface ModelPrediction {
  label: string;
  confidence: number;
  probabilities: Record<string, number>;
}

/**
 * Shared prediction response shape.
 * Mirrors src/inference/schemas.HierarchicalPrediction.to_dict().
 */
export interface PredictResponse {
  primary_prediction: "Normal" | "Pneumonia";
  primary_confidence: number;
  subtype_prediction: string | null;
  subtype_confidence: number | null;
  probabilities: Record<string, number>;
  model_outputs: {
    binary: ModelPrediction;
    subtype?: ModelPrediction;
  };
  disclaimer: string;
  heatmap_b64: string | null;
}
