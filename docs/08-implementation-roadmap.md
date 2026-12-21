# 08 - Implementation Roadmap

This roadmap preserves completed phases and adds dependency-ordered next steps. No phase is considered complete until acceptance criteria pass.

## Completed / baseline phases

| Phase | Status | Notes |
|---|---|---|
| 1-8 (core AI + backend + frontend integration) | Implemented (core) | Pixel-level change-aware assessment, storage, history/detail, PDF report |
| 9.1-9.3 (evaluation/failure analysis) | Implemented | Scripts and outputs present |
| 9.4 Severity-metric correction | Verified baseline (code/tests) | Mapping/index fix + regression tests committed; conditional severity metrics distinguished from global 5-class metrics |
| 9.4.1 Documentation baseline | Implemented (this docs set) | Establishes verified baseline and controlled roadmap |

## Forward roadmap

### Step 9.5 — Controlled model improvement
- **Status:** Proposed.
- **Depends on:** 9.4 committed, 9.4.1 docs baseline.
- **Scope:** Validation-only experiments to address minority damage-class collapse (minor/major) without contaminating held-out test.
- **Acceptance criteria:** Experiment plan with hypothesis, dataset split usage, metrics, stop criteria; no test-set tuning; reproducible config/logs; baseline metrics unchanged; improvement decision backed by validation evidence.
- **Risks:** Overfitting validation, class imbalance regressions, misleading aggregate gains.

### Step 9.6 — Model reliability documentation
- **Status:** Proposed.
- **Depends on:** 9.5 results (or explicit no-improvement decision).
- **Scope:** Document model card/limits, failure modes, confidence behavior, approved operating conditions.
- **Acceptance criteria:** Versioned model card; known-failure taxonomy; “decision support only” limitations; release checklist.
- **Risks:** Overclaiming reliability.

### Step 10 — Supabase connectivity, DB migration baseline, auth and app stabilization
- **Status:** Proposed (partially blocked by missing schema in repo).
- **Depends on:** 9.4.1.
- **Scope:** Codify Supabase schema/migrations/RLS assumptions, env/config docs, login/session UX, protected routes, end-to-end connectivity checks.
- **Acceptance criteria:** Reproducible migration baseline; auth login/logout/session flow; protected UI; backend/frontend integration smoke tests pass; no secrets committed.
- **Risks:** Schema drift, auth regressions, RLS misconfiguration.

### Step 11 — Image capture dates, geographic metadata, blur/cloud/shadow detection and alignment safeguards
- **Status:** Proposed.
- **Depends on:** Step 10.
- **Scope:** Capture/ingest metadata; QC checks before inference; user-visible QC outcomes.
- **Acceptance criteria:** Metadata stored and displayed; blur/cloud/shadow/alignment scores with thresholds; blocked/warned cases recorded; tests for validators.
- **Risks:** Missing EXIF/GPS, false positives/negatives, performance cost.

### Step 12 — Georeferenced imagery, GIS mapping, building footprints and building-level damage assessment
- **Status:** Proposed.
- **Depends on:** Steps 10-11.
- **Scope:** Georeferenced assets, map overlays, building footprints, per-building damage aggregation.
- **Acceptance criteria:** Map renders aligned layers; building-level records linked to assessment; spatial provenance stored; UI supports inspection.
- **Risks:** CRS misalignment, footprint data availability/licensing, model-to-building aggregation errors.

### Step 13 — Human verification, reviewer authorization, corrections, weathered-roof tags, pre-existing changes and audit history
- **Status:** Proposed.
- **Depends on:** Steps 10-12.
- **Scope:** Reviewer workflow and immutable audit log; corrections/tags; preserve original AI outputs.
- **Acceptance criteria:** Role-based review actions; correction/version history; original AI prediction unchanged; audit entries include actor/time/reason.
- **Risks:** Unauthorized edits, audit gaps, ambiguous correction semantics.

### Step 14 — Explainable AI, confidence calibration, Indian roof evaluation and regional adaptation
- **Status:** Proposed (research-intensive components).
- **Depends on:** Steps 9.6, 10-13.
- **Scope:** Explainability artifacts, calibrated confidence/uncertainty, India/regional evaluation.
- **Acceptance criteria:** Evidence overlays generated; confidence calibration documented; regional evaluation dataset/protocol defined; no unsupported generalization claims.
- **Risks:** Misleading explanations, calibration errors, domain-shift/data scarcity.

### Step 15 — Critical infrastructure prioritization, suggested response rankings and conditional evacuation routing
- **Status:** Conditional/Proposed.
- **Depends on:** Steps 11-14 and verified external data.
- **Scope:** POI-based prioritization; routing suggestions only with verified road conditions.
- **Acceptance criteria:** Priority scoring transparent; route suggestions show source/timestamp/disclaimer; human verification required; blocked when road data unverified.
- **Risks:** Unsafe routing, stale POI/road data, liability.

### Step 16 — Verified reports, one-page field rescue cards, final testing, deployment and research documentation
- **Status:** Proposed.
- **Depends on:** Steps 10-15.
- **Scope:** Verified report/card outputs, end-to-end QA, deployment hardening, final research docs.
- **Acceptance criteria:** Verification gate enforced; rescue card contains provenance/timestamp/limitations; test matrix passes; deployment/runbooks documented.
- **Risks:** Operational misuse, incomplete verification, missing runbook coverage.