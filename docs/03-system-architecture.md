# 03 - System Architecture

## Current architecture (implemented)

```text
User (browser)
  -> Next.js frontend (dashboard/new/history/detail)
  -> Axios API client (+ Supabase access token)
  -> FastAPI backend (/api/assessment/*)
      -> image validation
      -> preprocessing (9-channel tensor: pre, post, abs diff)
      -> Change-Aware U-Net inference
      -> statistics + damage level
      -> Supabase Postgres persistence (service role)
      -> Supabase Storage private bucket upload (images/mask/report PDF)
      -> signed URL generation (short-lived, on request)
  -> Frontend renders results + downloads report via signed URL
```

## Component boundaries

### Frontend (`frontend/`)
- **Responsibility:** user interaction, local file validation UX, API calls, result visualization.
- **Does not:** hold service-role keys, sign storage URLs, compute authoritative damage stats, or write DB directly for assessments.
- **Key files:** `src/lib/api/client.ts`, `src/lib/api/assessment.ts`, `src/components/assessment/*`, `src/app/*`.

### Backend (`backend/`)
- **Responsibility:** auth verification, authoritative validation, inference, persistence, storage, report generation, signed-URL access control.
- **Key files:** `api/assessment.py`, `services/auth_service.py`, `services/assessment_service.py`, `services/model_service.py`, `services/storage_service.py`, `services/asset_service.py`.

### AI (`ai/`)
- **Responsibility:** dataset loading, model definitions, training/validation/evaluation/analysis scripts, experiment artifacts.
- **Production coupling:** backend imports model/checkpoint/preprocessing conventions; production inference uses `best_model_change_aware.pth` and 5-class pixel output.

### Data services (Supabase)
- **Auth:** user identity via Supabase access token.
- **Postgres:** assessment/model/image/prediction/statistics records (inferred from code).
- **Storage:** private `assessments` bucket; objects accessed via backend-generated signed URLs.

## Trust and security boundaries (current)
- Client-supplied `user_id` is not trusted for ownership.
- Backend derives identity from verified bearer token.
- Storage paths are read from DB by backend; client cannot request arbitrary object signing.
- Signed URLs are short-lived.

## Target architecture deltas (proposed)
- Add QC/preflight and metadata extraction before inference.
- Add geospatial entities (location, footprints, building-level results).
- Add review/audit services (human correction/verification) with immutable logs.
- Add explainability/confidence artifacts as evidence, not truth.
- Add routing/prioritization services only behind verified-data and safety controls.
- Preserve original AI outputs; store human corrections as separate versioned records.