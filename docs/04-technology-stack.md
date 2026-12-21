# 04 - Technology Stack

## Current stack (implemented / in repo)

| Layer | Technology | Evidence / notes |
|---|---|---|
| Frontend framework | Next.js 16.3.1 (App Router), React 19, TypeScript | `frontend/package.json`, `frontend/src/app/*` |
| Frontend styling/UI | Tailwind CSS v4, Lucide icons, custom components | `frontend/package.json`, `src/components/*` |
| Frontend data/API | Axios | `src/lib/api/client.ts` |
| Frontend charts/maps | Recharts (used), Leaflet/react-leaflet (deps present, no map UI found) | `package.json`, dashboard/detail components |
| Backend API | FastAPI, Pydantic | `backend/requirements.txt`, `backend/main.py`, `backend/api/assessment.py` |
| Backend runtime | Python, Uvicorn | `backend/requirements.txt` |
| AI/ML | PyTorch, torchvision, NumPy, Pandas, Pillow | `backend/requirements.txt`, `ai/requirements.txt`, AI scripts |
| Model | Custom U-Net / Change-Aware U-Net (9 input channels, 5 classes) | `ai/unet.py`, `ai/unet_change_aware.py` |
| Auth/DB/Storage | Supabase (`supabase` Python client, `@supabase/supabase-js`) | backend/frontend services |
| PDF reporting | ReportLab (+ pypdf in requirements) | `backend/services/report_service.py` |

## Runtime/config (observed)
- Frontend env example: `frontend/.env.example` (`NEXT_PUBLIC_API_BASE_URL`, Supabase public URL/anon key).
- Backend requires `SUPABASE_URL` and `SUPABASE_SERVICE_ROLE_KEY` (loaded in `backend/services/supabase_service.py`); no backend `.env.example` in repo.
- Local venvs/node_modules exist in workspace but are environment artifacts, not documentation of supported deployment.

## Proposed additions (not implemented)
| Need | Candidate | Status |
|---|---|---|
| DB migrations/versioning | Supabase SQL migrations / CLI-managed migrations | Proposed |
| Image quality/alignment | OpenCV / scikit-image / numpy-based metrics | Proposed |
| Geospatial/map layers | PostGIS (if needed), GeoJSON, Leaflet/MapLibre | Proposed |
| Building footprints/POIs | OSM/authoritative geodata ingestion | Proposed (data-source dependent) |
| Explainability | Grad-CAM/segmentation saliency, calibration tooling | Proposed |
| Routing | Verified road-status source + routing engine | Conditional/Proposed |
| CI quality gates | lint/type/test workflows | Proposed |