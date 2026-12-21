# 02 - Current Implementation (Verified Baseline)

Evidence date: 2026-06-10. Source: read-only repository audit and local test execution.

## Implemented / verified

| Area | Status | Evidence |
|---|---|---|
| Change-aware U-Net (9-channel, 5-class) | Implemented | `ai/unet_change_aware.py`, `ai/dataset_change_aware.py`, `ai/preprocessing` logic mirrored in backend |
| Training/evaluation scripts (change-aware + legacy/experiments) | Implemented | `ai/train_change_aware.py`, `ai/evaluate_change_aware.py`, legacy `ai/train.py`, `ai/evaluate_model.py`, experiment scripts |
| Severity-metric correction (Step 9.4) | Verified (local tests) | `ai/analyze_hierarchical_damage.py`, `ai/test_hierarchical_metrics.py`; 11/11 regression tests passed; syntax checks passed |
| Held-out test evaluation artifact (Step 9.2) | Implemented artifact | `outputs/change_aware_test_evaluation/metadata.json` (test split, 281 samples, 18,415,616 px, epoch 3, val_loss 0.4699871812547956) |
| FastAPI assessment endpoints | Implemented | `backend/main.py`, `backend/api/assessment.py` (`/upload`, `/analyze`, `/history`, `/{id}`, `/{id}/assets`) |
| Auth verification (backend) | Implemented | `backend/services/auth_service.py` verifies Supabase bearer token; routes require `get_current_user` |
| Inference + stats + persistence pipeline | Implemented | `backend/services/assessment_service.py`, `model_service.py`, `assessment_repository.py` |
| Private storage + signed URLs | Implemented | `backend/services/storage_service.py`, `asset_service.py` (private bucket `assessments`, short-lived signed URLs) |
| PDF report generation | Implemented | `backend/services/report_service.py`; report path stored after upload; report failure does not fail assessment |
| Frontend app (Next.js App Router) | Implemented | `frontend/src/app/*` routes: dashboard, assessment/new, assessment/[id], history |
| Frontend API/auth integration | Implemented (code) | `frontend/src/lib/api/*` Axios client with Supabase token interceptor; typed assessment calls |
| Backend unit/integration-style tests (code) | Implemented (files present) | `backend/services/test_*.py`, `backend/tests` (empty dir) |

## Partially completed

| Area | Status | Gap |
|---|---|---|
| End-to-end auth UX | Partially completed | Backend verifies token; frontend has Supabase helpers but no login/signup/session-guard UI/routes observed |
| AI testing | Partially completed | Hierarchical regression + smoke tests pass; data-dependent tests require local xBD dataset/checkpoint and were not runnable in this audit |
| DB schema management | Partially completed | Code assumes Supabase tables/bucket; no SQL migrations/schema versioning in repo |
| Report “verification” | Partially completed | PDF exists, but no human verification/signoff workflow or verified-status model |
| Geospatial UI | Partially completed | Leaflet/react-leaflet deps present; no map usage in `frontend/src` |

## Blocked / pending

| Area | Status | Blocker / note |
|---|---|---|
| Step 9.5 controlled model improvement | Pending | Must start only after Step 9.4.1 documentation baseline; requires defined experiment protocol |
| Supabase migration baseline / RLS audit | Blocked (repo evidence missing) | No migrations/policies in repo; live Supabase state not audited |
| Login/session UX + protected routes | Pending | Product/UX decision and implementation needed |
| Building-level/geospatial/quality/XAI/review/routing features | Proposed | See roadmap; require schema/API/model/data changes |

## Known local/runtime notes
- Local uncommitted environment artifacts may exist (`backend/.env`, `venv/`, `node_modules/`, `.next/`, outputs) but are not source-of-truth documentation.
- `backend/app/main.py` is a minimal stub; `backend/main.py` is the effective API entrypoint that mounts assessment routes.
- Held-out test baseline: `outputs/change_aware_test_evaluation/` (preserved). Corrected severity validation outputs: `outputs/hierarchical_analysis_corrected/`. Original buggy severity outputs: `outputs/hierarchical_analysis/` (preserved).