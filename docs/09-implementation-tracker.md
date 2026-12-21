# 09 - Implementation Tracker

Snapshot date: 2026-06-10 (post Step 9.4 commit, documentation baseline).

## Tracker

| Item | Status | Evidence / note | Next action |
|---|---|---|---|
| Core pixel assessment pipeline | Implemented | AI + backend + frontend present | Maintain regression safety |
| Step 9.2 held-out test evaluation | Implemented | `outputs/change_aware_test_evaluation/` | Preserve as baseline; do not overwrite |
| Step 9.3 failure analysis | Implemented | analysis scripts/outputs | Use for Step 9.5 planning |
| Step 9.4 severity metric correction | Verified | commit `63dc8eb`; 11/11 tests passed | None (closed) |
| Step 9.4.1 documentation baseline | Implemented (docs) | `docs/*` created | Review/commit docs |
| Step 9.5 controlled model improvement | Proposed | not started | Define validation-only experiment plan |
| Step 9.6 model reliability docs | Proposed | - | After 9.5 decision |
| Step 10 app stabilization | Proposed / Partially blocked | auth UX/schema migrations missing | Design migration + auth flow |
| Step 11 metadata/QC safeguards | Proposed | no metadata/QC fields | Schema/API design first |
| Step 12 GIS/building-level | Proposed | no geo/building model | Requires 10-11 foundations |
| Step 13 human verification/audit | Proposed | no review workflow | Requires role/RLS design |
| Step 14 XAI/confidence/regional adaptation | Proposed | mask only; no calibration | Research protocol needed |
| Step 15 prioritization/routing | Conditional | no POI/road integrations | Requires verified data sources |
| Step 16 verified reports/rescue cards | Proposed | basic PDF only | Requires verification workflow |

## Current blockers
- No DB migration/schema versioning in repo.
- No frontend login/signup/session-guard UX despite backend bearer-token requirement.
- No geographic/POI/road-condition/Indian-roof regional datasets integrated.
- No reviewer role model / audit workflow.

## Immediate execution order (next)
1. Commit/approve Step 9.4.1 docs baseline.
2. Plan Step 9.5 validation-only experiments (no training in planning step unless approved).
3. Start Step 10 design: migration baseline + auth UX + connectivity smoke tests.