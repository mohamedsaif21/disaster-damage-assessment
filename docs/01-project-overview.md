# 01 - Project Overview

## Project
- **Name:** AI Disaster Damage Assessment & Decision Support System
- **Repository:** `disaster-damage-assessment`
- **Type:** Final-year project (AI/ML + full-stack web)
- **Status (baseline):** Core pixel-level damage assessment pipeline implemented; enhanced disaster-response features proposed.

## Problem
Post-disaster building damage assessment is often manual, slow, hard to scale, and difficult to perform immediately in the field. The project provides an AI-assisted workflow that compares pre- and post-disaster imagery and presents structured results for human decision support.

## Current objective (implemented scope)
1. Accept pre/post disaster images.
2. Validate image pair (type, size, format, dimensions, dimension match).
3. Preprocess into 9-channel change-aware input.
4. Run Change-Aware U-Net segmentation (5 classes).
5. Compute damage statistics and overall damage level.
6. Persist assessment metadata/results in Supabase.
7. Store private assets and deliver short-lived signed URLs.
8. Display results in web dashboard/detail/history views.
9. Generate a PDF report from persisted assessment data.

## Enhanced objective (proposed)
Evolve the system into a verified, geospatial, human-in-the-loop decision-support platform with quality safeguards, building-level assessment, explainability, confidence handling, regional adaptation, prioritization, and field-ready reporting. These are roadmap items, not completed functionality.

## Users / stakeholders (intended)
- Disaster response analysts/operators (primary).
- Reviewers/administrators for verification (proposed role separation).
- Field responders consuming verified summaries/rescue cards (proposed).

## Safety boundary
- Outputs are **assistive** and probabilistic.
- Satellite/aerial imagery cannot certify structural safety.
- The system cannot guarantee safe evacuation routes.
- Human verification is required before operational decisions or verified reports.