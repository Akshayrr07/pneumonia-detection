# Research Summary

This document summarizes the machine-learning research work and the metrics recorded in this repository. The shipped models' results come first; the later sections are earlier research.

## Shipped Models

| Shipped model (884 test images) | Accuracy | Sensitivity | Specificity |
|---|---|---|---|
| Normal vs Pneumonia | 97.40% | 98.90% | 93.50% |
| Bacterial vs Viral (positive = viral) | 77.12% | 77.93% | 76.68% |
| Both stages, three classes | 81.11% | | |

The subtype is wrong in about 1 of 4 pneumonia cases. The models were tested only on images from the same sources as training.

## Dataset Construction

The checked-in, deduplicated `data/metadata/master_registry.csv` contains 5,891 records from two current source labels: `dataset_1` and `dataset_2`. `dataset_3` appears only in the duplicates log.

All 5,891 of 5,891 registry images match, by SHA-256, a file in [tolgadincer/labeled-chest-xray-images](https://www.kaggle.com/datasets/tolgadincer/labeled-chest-xray-images) (5,827 of them, judged by file name) or [paultimothymooney/chest-xray-pneumonia](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) (the other 64). Both republish Kermany, Zhang and Goldbaum, [Mendeley Data rscbjbr9sj](https://data.mendeley.com/datasets/rscbjbr9sj/3), licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/): chest X-rays of children aged one to five from Guangzhou. Exact duplicates were removed and images are resized for the models.

The datasets were not used directly in their raw form. Instead, their folder structures and labels were audited, normalized, and merged into a single master registry.

The normalized class set is:

- `Normal`
- `Bacterial`
- `Viral`

Each image record includes:

- image ID
- original file path
- source dataset
- original label
- normalized label
- encoded label
- SHA256 hash
- perceptual hash
- flagged status

Exact duplicate images were removed using SHA256 hashing. The resulting controlled dataset contains 5,891 unique X-rays.

## Splitting Strategy

The dataset was split into:

- 70% training
- 15% validation
- 15% testing

The split is stratified by encoded label. Leakage checks verify that image paths do not overlap across train, validation, and test sets.

Class weights are calculated from the training distribution to reduce the effect of class imbalance.

## Model Families Evaluated

The research phase evaluated multiple CNN-based approaches:

- Custom lightweight CNN
- MobileNetV2
- EfficientNet-B0
- ResNet18
- DenseNet121 support in the modular codebase

The project also contains ensemble evaluation utilities for combining probabilities through soft voting and weighted soft voting.

## Three-Class Classification (earlier research)

The first modeling approach treated the problem as direct three-class classification:

```text
Normal vs Bacterial Pneumonia vs Viral Pneumonia
```

The models consistently achieved approximately 74-77% accuracy. The viral class was the most difficult class to separate.

This result showed that the model could learn useful X-ray features, but it also exposed the limitation of forcing a single classifier to separate all categories in one step.

## Binary Pneumonia Detection (earlier research)

The next experiment simplified the task to:

```text
Normal vs Pneumonia
```

This binary model achieved 93.78% accuracy, confirming that the dataset and training pipeline are effective for detecting pneumonia presence.

## Subtype Classification (earlier research)

For images already identified as pneumonia, a second model was trained for:

```text
Bacterial Pneumonia vs Viral Pneumonia
```

The subtype classifier achieved approximately 75.67% accuracy. This confirms that bacterial-versus-viral separation is a harder classification problem and should be represented honestly in the final system.

## Final Modeling Direction

Based on the experimental results, the system is designed as a hierarchical classifier:

1. Detect whether the image is normal or pneumonia.
2. If pneumonia is detected, classify the subtype as bacterial or viral.

This design is more aligned with the observed model strengths and creates a clearer production inference flow.

## Ensemble Direction

The repository includes foundations for soft and weighted probability voting. Ensemble evaluation remains valuable for research and may be used to improve robustness, but the production API should expose a stable prediction contract independent of whether the underlying model is a single checkpoint, hierarchical pair, or ensemble.

## Current Limitations

- The raw datasets are not included in the repository due to size.
- No external validation: all images come from the same paediatric collection.
- Checked-in split CSVs use portable relative, forward-slash paths; any local regeneration must preserve that format.
- Some experiment scripts under `experiments/research_scripts/` are legacy research scripts and should be consolidated before production use.
- Three-class bacterial-versus-viral classification remains challenging.
- The project is not a certified medical diagnostic system.

## Next Research Improvements

- ROC/AUC analysis
- sensitivity and specificity reporting
- calibration analysis
- threshold tuning for pneumonia detection
- Grad-CAM explainability
- external validation on unseen datasets
- model-card documentation for each checkpoint
