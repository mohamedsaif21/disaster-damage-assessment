# 09 - Implementation Tracker

Snapshot date: 2026-06-10 (post Step 9.5.2 runner/benchmark prep).

## Tracker

| Item | Status | Evidence / note | Next action |
|---|---|---|---|
| Core pixel assessment pipeline | Implemented | AI + backend + frontend present | Maintain regression safety |
| Step 9.2 held-out test evaluation | Implemented | `outputs/change_aware_test_evaluation/` | Preserve as baseline; do not overwrite |
| Step 9.3 failure analysis | Implemented | analysis scripts/outputs | Use for Step 9.5 planning |
| Step 9.4 severity metric correction | Verified | commit `63dc8eb`; 11/11 tests passed | None (closed) |
| Step 9.4.1 documentation baseline | Implemented (docs) | `docs/*`, commit `520115f` | None (closed) |
| Step 9.5.1 readiness audit | Verified (audit) | dataset/splits/checkpoint/env/compute documented in chat; no code changes | None |
| Step 9.5.2 runner + CPU benchmark | Verified (closure-ready, CPU-only smoke) | `ai/experiment_runner.py`, `ai/test_experiment_runner_metrics.py` (5/5 pass on 2026-06-10 verification); `ai/test_hierarchical_metrics.py` (11/11 pass). Smoke runs under `outputs/experiments_step95/`: `smoke_cpu_micro_20260610` (2/2 batches, 18.93s epoch, peak RSS 1.52GB) and `smoke_cpu_bounded_20260610_v2` (20/10 batches, 122.72s epoch, peak RSS 1.74GB, run-local checkpoint saved) — both train/val only, seed 42, deterministic, provenance/manifests/CMs written. Leftover `smoke_cpu_bounded_20260610` contains only config/provenance from a timed-out attempt (no metrics). Run IDs contain `20260610` but provenance timestamps are UTC `2026-12-21` (naming mismatch; provenance is authoritative). **Not E0/full validation.** | Approve GPU/full E0 plan; provision CUDA env |
| Step 9.5 controlled model improvement (E0+) | Proposed / blocked on compute | CPU full E0 estimated ~8.3h/5 epochs (rough, from micro benchmark) | Run timed larger smoke on GPU/approved CPU window before E0 |
| Step 9.6 model reliability docs | Proposed | - | After 9.5 decision |
| Step 10 app stabilization | Proposed / Partially blocked | auth UX/schema migrations missing | Design migration + auth flow |
| Step 11 metadata/QC safeguards | Proposed | no metadata/QC fields | Schema/API design first |
| Step 12 GIS/building-level | Proposed | no geo/building model | Requires 10-11 foundations |
| Step 13 human verification/audit | Proposed | no review workflow | Requires role/RLS design |
| Step 14 XAI/confidence/regional adaptation | Proposed | mask only; no calibration | Research protocol needed |
| Step 15 prioritization/routing | Conditional | no POI/road integrations | Requires verified data sources |
| Step 16 verified reports/rescue cards | Proposed | basic PDF only | Requires verification workflow |

## Current blockers
- No CUDA GPU on current machine; CPU-only full 5-epoch E0 is likely impractical (~85.9 min/epoch, ~7.16 hr/5 epochs from bounded 20/10 smoke; linear-scaling assumption, CPU load/thermal throttling not modeled).
- `ai/venv` not provisioned for experiments; system Python has required packages but env is not pinned/isolated. `ai/requirements.txt` is unpinned (no CUDA/CPU torch variant specified).
- Incomplete timed-out run folder `outputs/experiments_step95/smoke_cpu_bounded_20260610` (config/provenance only) exists; do not interpret as a result.
- Run IDs use `20260610` while manifests record actual UTC execution on `2026-12-21` (operator naming error); provenance timestamps are authoritative.
- No DB migration/schema versioning in repo.
- No frontend login/signup/session-guard UX despite backend bearer-token requirement.
- No geographic/POI/road-condition/Indian-roof regional datasets integrated.
- No reviewer role model / audit workflow.

## Immediate execution order (next)
1. Review/commit Step 9.5.2 runner + docs (no production model changes).
2. Provision CUDA-capable environment (or approve long CPU window) and run a larger bounded smoke (e.g., 20 train/10 val) to confirm stability/resource use.
3. Run full 5-epoch E0 baseline on train/val only with fixed seed/config; then one-factor experiments per protocol.
4. Start Step 10 design in parallel only when AI experiment window is idle: migration baseline + auth UX + connectivity smoke tests.