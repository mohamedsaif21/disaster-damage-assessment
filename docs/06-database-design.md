# 06 - Database Design

## Status
**Partially completed / blocked for enhancement work.** The repository contains code that assumes Supabase Postgres tables and a private Storage bucket, but **no SQL migrations or schema versioning files** were found. The schema below is an inferred baseline from code usage and must be confirmed against live Supabase before migrations.

## Inferred existing entities (from code)

| Entity | Key fields (inferred) | Evidence |
|---|---|---|
| `users` | `id`, `email` | `auth_service.ensure_user_profile()` upsert |
| `assessment_models` | `id`, `name`, `architecture`, `checkpoint`, `input_channels`, `output_classes`, `epoch`, `validation_loss` | `model_repository.py`, `register_model.py` |
| `assessments` | `id`, `user_id`, `model_id`, `status`, `damage_level`, `damage_percentage`, `total_pixels`, `damage_pixels`, `report_storage_path`, timestamps | `assessment_repository.py` |
| `assessment_images` | `id`, `assessment_id`, `image_type(before/after)`, `filename`, `storage_path`, `content_type`, `format`, `width`, `height`, `size_bytes`, `created_at` | `assessment_repository.py` |
| `assessment_predictions` | `id`, `assessment_id`, `mask_width`, `mask_height`, `predicted_classes`, `mask_storage_path`, `created_at` | `assessment_repository.py` |
| `assessment_class_statistics` | `id`, `assessment_id`, `class_id`, `class_name`, `pixel_count`, `percentage`, `created_at` | `assessment_repository.py` |
| Storage bucket | `assessments` (private), paths like `{assessment_id}/before.*`, `after.*`, `prediction-mask.png`, `report.pdf` | `storage_service.py` |

## Constraints/invariants (inferred)
- `assessments.user_id` is owner identity from verified token (not client-supplied).
- One prediction per assessment assumed by current read pattern.
- Image types expected: `before`, `after`.
- Class IDs fixed to 0-4.
- Asset URLs must be short-lived signed URLs; bucket private.

## Proposed schema extensions (not implemented)
| Phase | Proposed change | Purpose |
|---|---|---|
| 10 | Migration baseline, RLS/policies, indexes, FK documentation | Make schema auditable/reproducible |
| 11 | Image capture timestamps, GPS/EXIF metadata, QC flags/scores, alignment metrics | Quality/geographic evidence |
| 12 | Assessment location/geom/CRS, building footprints, building damage results | Geospatial/building-level analysis |
| 13 | Review actions/audit log, verification status, corrected labels, tags (weathered roof/pre-existing) | Human-in-the-loop; preserve original AI output |
| 14 | Confidence/uncertainty fields, explainability artifact refs, region tags | Trust/calibration/regional evaluation |
| 15 | Critical facilities/POIs, priority scores, road-condition snapshots, route suggestions (conditional) | Prioritization/routing with provenance |
| 16 | Verification records/signoff, rescue-card artifacts | Verified field outputs |

## Design rules for future migrations
- Additive, backward-compatible migrations where possible.
- Never overwrite original AI prediction/statistics on human correction; store corrections as new versioned rows/events.
- Record actor, timestamp, reason, and source for verification/corrections.
- Store provenance for external data (POIs, roads, imagery metadata).
- Do not store secrets in DB rows or logs.