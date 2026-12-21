# 12 - Risks and Safeguards

## Safety and ethics safeguards (non-negotiable)
- **Decision support only.** Outputs are probabilistic model estimates.
- **No structural-safety certification.** Satellite/aerial imagery cannot certify a building is safe or unsafe to enter.
- **No guaranteed-safe routing.** Evacuation routes are conditional suggestions and require verified road-condition data, timestamp/source display, and human approval.
- **Human verification required** before operational action, public communication, or “verified” report/card release.
- **Preserve original AI outputs.** Human corrections/tags must be stored as separate versioned records with actor/time/reason.

## Technical risks

| Risk | Impact | Safeguard |
|---|---|---|
| Severity/metric bugs | False evaluation claims | Regression tests; confusion-matrix reconciliation; immutable baselines |
| Model minority-class collapse | Missed/incorrect damage severity | Per-class reporting; confidence/uncertainty flags; human review; controlled experiments |
| Schema drift (no migrations) | Broken deploys/data inconsistency | Create migration baseline; versioned schema; staging verification |
| Auth/RLS misconfiguration | Data leakage | Server-side token verification; ownership checks; RLS tests; least privilege |
| Missing EXIF/GPS/CRS | Wrong geospatial conclusions | Explicit missing-metadata state; block geospatial claims when provenance absent |
| QC false positives/negatives | Bad inputs accepted or good inputs rejected | Tune thresholds on labeled data; show warn/block reasons; human override with audit |
| Geospatial misalignment | Incorrect building/map overlays | CRS/transform validation; alignment score; visual QA |
| Unsafe routing/prioritization | Harmful operational guidance | Conditional feature flag; verified road/POI sources only; disclaimers; human signoff |
| Overclaimed explainability | Misleading trust | Label explanations as evidence; include confidence/limitations |
| Domain shift (Indian roofs/weathered/clay) | Systematic misclassification | Regional dataset/evaluation; region-specific calibration; no global claim |

## Data/privacy safeguards
- Do not log secrets, tokens, or raw sensitive payloads.
- Keep Supabase service-role key server-side only.
- Treat location and disaster imagery as sensitive operational data; apply least-privilege access.
- Document data provenance and retention for external datasets (POIs, roads, imagery).