# 10 - AI Evaluation

## Current model (production-facing)
- **Model:** Change-Aware U-Net (`ai/unet_change_aware.py`)
- **Checkpoint:** `ai/checkpoints/best_model_change_aware.pth` (epoch 3, val_loss 0.4699871812547956 per metadata)
- **Input:** 9 channels (pre RGB, post RGB, absolute difference), 256x256.
- **Classes (5):** 0 Background, 1 No Damage, 2 Minor Damage, 3 Major Damage, 4 Destroyed.
- **Damage pixels (operational):** classes 2+3+4 (per backend stats).

## Held-out test baseline (preserved)
Source: `outputs/change_aware_test_evaluation/` (Step 9.2, split=test, 281 samples, 18,415,616 pixels).

| Class | Precision | Recall | F1 | IoU |
|---|---:|---:|---:|---:|
| Background | 0.9809 | 0.9844 | 0.9827 | 0.9659 |
| No Damage | 0.5418 | 0.6135 | 0.5754 | 0.4039 |
| Minor Damage | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Major Damage | 0.1436 | 0.0235 | 0.0404 | 0.0206 |
| Destroyed | 0.1928 | 0.3269 | 0.2425 | 0.1380 |

**Interpretation (evidence-based):** strong background/no-damage separation; severe minority damage-class collapse (especially Minor Damage). Not suitable for unsupervised operational damage grading.

## Corrected severity metrics (Step 9.4, validation analysis)
- **Bug fixed:** background/no-damage predictions (0/1) were previously shifted into severity space and could become negative indices; NumPy negative indexing wrapped them into wrong classes, corrupting severity confusion.
- **Correct mapping:** evaluate only GT damage pixels (2-4). GT 2/3/4 -> Minor/Major/Destroyed. Pred 2/3/4 -> same. Pred 0/1 -> `Missed Damage` (explicit bucket, not a damage class).
- **Guard:** metric function rejects out-of-range/negative indices.
- **Consistency check:** corrected `outputs/hierarchical_analysis_corrected/severity_metrics.csv` matches confusion matrix totals exactly (total 328,587; diagonal 40,623; Missed Damage column = 278,245).

### Conditional severity metrics (corrected, validation)
| Class | Precision | Recall | F1 | IoU |
|---|---:|---:|---:|---:|
| Minor | 0.3333 | 0.00000815 | 0.0000163 | 0.00000815 |
| Major | 0.4350 | 0.02206 | 0.0420 | 0.02145 |
| Destroyed | 0.8586 | 0.4469 | 0.5879 | 0.4163 |
| Missed Damage | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

**Important distinction:** These are *conditional severity metrics* (conditioned on GT damage pixels). They must not be reported as global 5-class performance. Global held-out performance remains the Step 9.2 test artifact.

## Known AI limitations
- Pixel segmentation only; no building-instance boundaries.
- No confidence calibration/uncertainty output.
- No explainability overlays beyond mask.
- No geospatial alignment/CRS reasoning.
- No regional adaptation (Indian roofs/clay tiles/weathered roofs) evidence.
- No pre-existing-vs-disaster causality reasoning.
- Validation/test datasets are xBD-based; real-world generalization unproven.

## Evaluation rules going forward
- Never tune on held-out test set.
- Keep baseline artifacts immutable.
- Report per-class metrics, confusion matrices, and pixel totals.
- Separate conditional analyses from global metrics.
- Any new model claim requires dataset/split/checkpoint provenance.