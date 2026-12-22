/**
 * Test results of the shipped models, on 884 test images at a 0.5 threshold.
 * Counts and point values: metrics.json (copied from the training run's
 * outputs/). 95% intervals and baselines: outputs/training_results.md (Wilson
 * for proportions, Hanley-McNeil for AUC). Epochs: training.json, parsed from
 * outputs/kaggle_run.log.
 */
export type Value = { value: number; low: number; high: number; count?: string };

export type Stage = {
  name: string;
  question: string;
  testImages: number;
  accuracy: Value;
  /** Accuracy of always answering with the most common test class, in percent. */
  baseline: { value: number; answer: string };
};

export const STAGES: Stage[] = [
  {
    name: "Stage 1",
    question: "Normal or pneumonia",
    testImages: 884,
    accuracy: { value: 97.4, low: 96.13, high: 98.26, count: "861 of 884" },
    baseline: { value: 72.17, answer: "pneumonia" },
  },
  {
    name: "Stage 2",
    question: "Bacterial or viral",
    testImages: 638,
    accuracy: { value: 77.12, low: 73.7, high: 80.21, count: "492 of 638" },
    baseline: { value: 65.2, answer: "bacterial" },
  },
  {
    name: "Both stages",
    question: "Normal, bacterial or viral",
    testImages: 884,
    accuracy: { value: 81.11, low: 78.4, high: 83.55, count: "717 of 884" },
    // 416 of 884 test images are bacterial (row sums of the confusion matrix).
    baseline: { value: 47.06, answer: "bacterial" },
  },
];

/** `auc` is a fraction; sensitivity and specificity are percentages. */
export const BINARY = {
  sensitivity: { value: 98.9, low: 97.75, high: 99.47, count: "631 of 638" },
  specificity: { value: 93.5, low: 89.7, high: 95.96, count: "230 of 246" },
  auc: { value: 0.9957, low: 0.992, high: 0.9993 },
};
export const SUBTYPE = {
  sensitivity: { value: 77.93, low: 72.02, high: 82.88, count: "173 of 222" },
  specificity: { value: 76.68, low: 72.39, high: 80.49, count: "319 of 416" },
  auc: { value: 0.8438, low: 0.809, high: 0.8786 },
};

export const THREE_CLASS = [
  {
    name: "Normal",
    sensitivity: { value: 93.5, low: 89.7, high: 95.96, count: "230 of 246" },
    specificity: { value: 98.9, low: 97.75, high: 99.47, count: "631 of 638" },
  },
  {
    name: "Bacterial",
    sensitivity: { value: 75.96, low: 71.63, high: 79.82, count: "316 of 416" },
    specificity: { value: 89.53, low: 86.43, high: 91.99, count: "419 of 468" },
  },
  {
    name: "Viral",
    sensitivity: { value: 77.03, low: 71.06, high: 82.07, count: "171 of 222" },
    specificity: { value: 83.23, low: 80.2, high: 85.88, count: "551 of 662" },
  },
];
/** No interval: the confusion matrix does not determine one. */
export const THREE_CLASS_MACRO_AUC = 0.9315;

export const REPO_URL = "https://github.com/Akshayrr07/pneumonia-detection";
