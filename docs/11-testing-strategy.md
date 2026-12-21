# 11 - Testing Strategy

## Current state

| Layer | Existing tests | Status |
|---|---|---|
| AI metric logic | `ai/test_hierarchical_metrics.py` | Verified (11/11 passed in Step 9.4 closure) |
| AI smoke/model scripts | `ai/test_unet.py`, `test_model.py`, `test_dataset.py`, `test_dataloader.py`, `test_training_step.py`, `test_change_aware.py` | Present; many data/checkpoint dependent |
| Backend services/API | `backend/services/test_*.py` (auth, assets, storage, report, prediction mask, assessment repo/service, integration-style tests) | Present; execution not run in this audit |
| Frontend | no test script/config observed | Gap |
| E2E | none observed | Gap |

## Minimum gates before feature work

### Step 9.5 (model experiments)
- Run hierarchical regression tests and relevant AI metric tests.
- Record exact command, environment, dataset split, checkpoint, and output path.
- No held-out test tuning; preserve baseline outputs.

### Step 10 (stabilization)
- Backend: run `pytest` for service/API tests touching auth/storage/assessment.
- Frontend: run `npm run lint` and `npm run build` (or documented equivalent).
- Smoke test: auth -> upload/analyze -> history/detail/assets/report.

### Steps 11-16 (new features)
- Unit tests for validators/scoring/mapping logic.
- API contract tests for new/changed endpoints.
- Migration tests (apply/rollback on clean DB) before production use.
- Frontend component/integration tests for critical flows.
- Security tests for ownership/RLS/role checks.
- E2E tests for upload->QC->analysis->review->report.

## Required evidence for every change
- Commands run and pass/fail result.
- Affected files.
- Data/checkpoint provenance for AI outputs.
- Confirmation no baseline artifact was overwritten.

## Known test blockers
- `ai/venv` missing scientific deps; system/backend Python used for some checks.
- Data-dependent AI tests require local xBD dataset at configured Windows path.
- No CI workflow documented in repo.