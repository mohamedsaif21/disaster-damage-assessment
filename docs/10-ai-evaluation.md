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

## Step 9.5.2 experiment runner (verified, not a baseline)
- **Runner:** `ai/experiment_runner.py` (separate from `ai/train_change_aware.py`; default training script unchanged).
- **Reproducibility controls:** Python/NumPy/PyTorch seeding (`random`/`numpy`/`torch` + CUDA seeds), optional deterministic mode (`use_deterministic_algorithms`, cudnn deterministic/benchmark off, `CUBLAS_WORKSPACE_CONFIG`), DataLoader generator + worker init seeding, pinned config JSON, split CSV SHA-256, command/git SHA/dirty status, package versions, run manifest, production-checkpoint SHA-256 recorded.
- **Safety controls:** train/val only (`--split` choices `val` only); output dir must be new unless `--overwrite`; checkpoints save only inside run dir (`--save-checkpoint`); no production checkpoint write path; test split not loaded.
- **Metrics logged (per epoch):** global 5-class confusion matrix (`rows=actual_ground_truth, cols=predicted`), per-class precision/recall/F1/IoU/support/TP/FP/FN, pixel accuracy, train/val loss, macro IoU (all 0-4 / foreground 1-4 / damage 2-4 / minority 2-3), macro recall (damage 2-4 / minority 2-3). Invalid class indices raise `ValueError`.
- **Selection policy:** metrics logged only; no production checkpoint modified.
- **Tests (2026-06-10 re-verified):** `python test_experiment_runner_metrics.py` => 5/5 pass; `python test_hierarchical_metrics.py` => 11/11 pass.
- **Smoke runs (CPU, train/val only, seed 42, deterministic, batch 2, 1 epoch; not E0/full validation):**
  - `smoke_cpu_micro_20260610` (provenance UTC `2026-12-21T06:26:01Z`, run-id date is naming mismatch): max 2 train/2 val batches, epoch 18.93s, total 19.19s, peak RSS 1,520,291,840 B (~1.52 GB), finite losses (train 1.4394 / val 1.4103), metrics+CMs written.
  - `smoke_cpu_bounded_20260610_v2` (provenance UTC `2026-12-21T06:37:26Z`): max 20 train/10 val batches, epoch 122.72s, total 123.99s, peak RSS 1,735,467,008 B (~1.74 GB), finite losses (train 1.3636 / val 1.3872), metrics+CMs+run-local checkpoint written. Run-local checkpoint path stayed inside run dir.
  - `smoke_cpu_bounded_20260610` is an incomplete timed-out attempt (config/provenance only; no summary/metrics) — ignore.
- **Throughput estimate (bounded smoke, rough):** 20/1120 train batches + 10/140 val batches measured. Linear scaling gives ~5154s/epoch = 85.90 min/epoch = ~7.16 hr for 5 epochs (same machine/config/load assumptions; thermal throttling not modeled). Micro smoke gave ~99.4 min/epoch; bounded run is the better estimate but still rough.
- **Limitations:** no CUDA/GPU measured; no full E0; partial validation only; no test split used; run-id dates do not match UTC timestamps (provenance authoritative); `ai/requirements.txt` unpinned.