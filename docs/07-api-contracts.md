# 07 - API Contracts

## Current backend endpoints (implemented)

Base: FastAPI (`backend/main.py` mounts `backend/api/assessment.py`).

| Method | Path | Auth | Request | Response (summary) | Notes |
|---|---|---|---|---|---|
| GET | `/` | No | - | service status JSON | basic root |
| GET | `/health` | No | - | `{status:"ok"}` | health check |
| POST | `/api/assessment/upload` | Bearer required | multipart `before_image`, `after_image` | validation success + image metadata/dimensions | no persistence/inference |
| POST | `/api/assessment/analyze` | Bearer required | multipart `before_image`, `after_image` | `AssessmentResponse` (id, images, prediction summary, statistics, model) | runs inference + persistence + asset upload + report attempt |
| GET | `/api/assessment/history?limit=` | Bearer required | optional `limit` 1..100 | `AssessmentHistoryResponse` | newest first; owner-scoped by verified token |
| GET | `/api/assessment/{assessment_id}` | Bearer required | path id (string) | `AssessmentDetail` | 404 unknown/malformed id; 403 non-owner |
| GET | `/api/assessment/{assessment_id}/assets` | Bearer required | path id | `AssessmentAssetsResponse` (signed URLs or null, `expires_in`) | signs only existing private assets after ownership check |

## Contract notes (current)
- Auth: `Authorization: Bearer <Supabase access token>` verified server-side.
- Ownership: backend derives user from token; client never sends `user_id`.
- Error behavior: 400/413 validation, 401 auth, 403 ownership, 404 missing.
- Storage: no public bucket URLs; signed URLs are temporary.
- Reports: `report_url` may be null if report generation/upload failed.

## Known implementation gaps
- No OpenAPI contract file committed as source-of-truth artifact beyond FastAPI schema.
- No versioned `/v1` prefix.
- No endpoints for QC metadata, geospatial data, building-level results, reviews/corrections, explainability evidence, prioritization, or routing.

## Proposed additive API extensions (not implemented)
| Phase | Endpoint area | Purpose |
|---|---|---|
| 11 | `/analyze` metadata fields or `/assessments/{id}/metadata`; QC result payload | capture date/geo metadata; blur/cloud/shadow/alignment safeguards |
| 12 | `/assessments/{id}/map`, `/buildings`, GeoJSON assets | georeferenced map and building-level results |
| 13 | `/assessments/{id}/reviews`, `/corrections`, `/verification` | human approval/correction/audit; preserve original AI output |
| 14 | `/assessments/{id}/explainability`, confidence fields | XAI evidence + uncertainty |
| 15 | `/assessments/{id}/priorities`, `/routes` (conditional) | critical infrastructure prioritization; verified routing suggestions only |
| 16 | `/assessments/{id}/rescue-card`, verified report endpoints | field-ready verified outputs |

## Compatibility rule
Existing response fields used by the frontend must remain backward compatible unless a versioned contract migration is planned and documented.