# 05 - Feature Requirements

Status labels: Implemented / Partially completed / Proposed / Conditional.

## A. Core assessment (current)

| ID | Requirement | Status | Acceptance criteria (baseline) |
|---|---|---|---|
| FR-001 | Upload pre/post images | Implemented | API accepts multipart `before_image`/`after_image`; rejects missing/invalid inputs |
| FR-002 | Validate image type/size/format/dimensions/match | Implemented | PNG/JPEG only; <=10MB; >=256x256; same dimensions; invalid cases return 4xx |
| FR-003 | Change-aware damage inference | Implemented | 9-channel input (pre/post/diff), 5-class mask output, deterministic class IDs |
| FR-004 | Damage statistics and level | Implemented | Returns total/damage pixels, percentage, per-class stats, damage level |
| FR-005 | Persist assessment | Implemented | Assessment, images, prediction, class stats stored with authenticated owner |
| FR-006 | Private asset delivery | Implemented | Signed short-lived URLs generated only by backend after ownership check |
| FR-007 | Assessment history/detail UI | Implemented | Dashboard/history/detail pages render stored data; errors mapped for 401/403/404/network |
| FR-008 | PDF report | Partially completed | PDF generated from persisted record and downloadable; no verification/signoff workflow |

## B. Enhanced requirements (proposed)

| ID | Requirement | Status | Acceptance criteria |
|---|---|---|---|
| FR-010 | Capture date/time & geo metadata | Proposed | Metadata schema defined; API accepts/validates; UI displays; missing metadata handled explicitly |
| FR-011 | Blur/cloud/shadow/alignment QC | Proposed | QC checks run pre-inference; scores/flags stored; user sees pass/warn/block with reasons |
| FR-012 | Building-level damage assessment | Proposed | Per-building records (footprint/id, damage class/confidence) generated and displayed; pixel-level result retained |
| FR-013 | Interactive geospatial damage map | Proposed | Map renders georeferenced imagery/mask/buildings; layer toggle; no misaligned overlay without CRS/transform |
| FR-014 | Critical infrastructure prioritization | Proposed | Hospitals/schools/fire stations/shelters identified; priority score explainable and auditable |
| FR-015 | Human approval/correction/verification history | Proposed | Reviewer can approve/correct; original AI output preserved; immutable audit log with actor/time/reason |
| FR-016 | Weathered/clay-tiled roof correction | Proposed | Known confusion cases tagged/corrected via rules or model update; evaluation shows no unmanaged regression |
| FR-017 | Pre-existing structural change identification | Proposed | Output distinguishes likely pre-existing vs disaster-related change with confidence and evidence |
| FR-018 | Explainable AI evidence | Proposed | Visual explanation artifact (overlay/heatmap) linked to assessment; includes limitations text |
| FR-019 | Confidence/uncertainty handling | Proposed | Per-assessment/per-class confidence and uncertainty shown; low-confidence cases flagged for review |
| FR-020 | Indian roof evaluation/regional adaptation | Proposed | Region-tagged evaluation dataset/protocol; metrics reported separately; no global claim without evidence |
| FR-021 | Evacuation route suggestions (conditional) | Conditional | Uses verified road-condition data; shows timestamp/source/disclaimer; human approval required; no “guaranteed safe” claim |
| FR-022 | Verified reports & one-page field rescue cards | Proposed | Verification status required for “verified” label; rescue card generated from verified data; audit trail included |

## Non-functional requirements
- **Security:** no service-role keys in frontend; ownership enforced server-side; auditability for reviews.
- **Reliability:** report/asset failures handled without corrupting assessment records.
- **Traceability:** model/checkpoint/version and evaluation provenance recorded.
- **Safety:** decision-support only; no structural-safety certification; no guaranteed-safe routing.