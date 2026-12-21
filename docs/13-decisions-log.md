# 13 - Decisions Log

## Accepted / recorded (baseline)

| ID | Date | Decision | Rationale | Status |
|---|---|---|---|---|
| D-001 | 2026-06-10 | Treat Step 9.4 as closed after commit `63dc8eb` and passing regression checks. | Severity mapping/index bug fixed; tests and metric/confusion reconciliation verified. | Accepted |
| D-002 | 2026-06-10 | Keep corrected severity outputs separate (`outputs/hierarchical_analysis_corrected/`) and preserve original/held-out baselines. | Prevents metric-history contamination. | Accepted |
| D-003 | 2026-06-10 | Distinguish conditional severity metrics from global 5-class metrics. | They answer different questions and have different denominators. | Accepted |
| D-004 | 2026-06-10 | Do not start Step 9.5/model changes until documentation baseline exists. | Ensures roadmap and risks are explicit before further experiments. | Accepted |

## Open decisions (unresolved)

| ID | Decision needed | Why it matters | Blocking |
|---|---|---|---|
| O-001 | Backend entrypoint standard (`backend/main.py` vs `backend/app/main.py`) | Avoid deployment/runtime confusion | Step 10 |
| O-002 | Auth UX scope (email/password, magic link, SSO) and route protection behavior | Backend requires bearer token; frontend lacks login flow | Step 10 |
| O-003 | Supabase migration source of truth and RLS policy model | No schema migrations in repo; required for safe feature expansion | Step 10+ |
| O-004 | Geospatial data model (point/footprint/raster CRS/storage) | Affects QC/map/building features | Step 11-12 |
| O-005 | Reviewer roles/permissions and correction workflow semantics | Required for verification/audit | Step 13 |
| O-006 | Explainability/confidence method suitable for segmentation model | Must be evidence-based and non-misleading | Step 14 |
| O-007 | Indian/regional dataset source and labeling protocol | Needed for domain adaptation claims | Step 14 |
| O-008 | Verified road-condition/POI data sources and licensing | Routing/prioritization safety and legality | Step 15 |
| O-009 | “Verified report/rescue card” signoff policy | Controls operational misuse | Step 16 |