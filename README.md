# Backend API

The FastAPI backend uses PostgreSQL database `road_damage_detection` and stores
uploaded images and generated artifacts under `backend/storage/`.

## Run locally

```bash
cd backend
source venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

By default, the API connects to:

```text
postgresql+psycopg://postgres@localhost:5432/road_damage_detection
```

Override `DATABASE_URL` in the shell if your PostgreSQL role or connection
settings differ. The Next.js frontend defaults to `http://127.0.0.1:8000`; set
`NEXT_PUBLIC_API_BASE_URL` when the API runs at another address.

The interactive API reference is available at `http://127.0.0.1:8000/docs`.

## Endpoints

- `POST /api/v1/batches` — upload up to 20 JPG, PNG, or WEBP images.
- `GET /api/v1/batches/{batch_id}` — check batch and per-image status.
- `GET /api/v1/images` — list the dataset and latest analysis summaries.
- `GET /api/v1/images/{image_id}` — view image and analysis history.
- `POST /api/v1/images/{image_id}/analyses` — start a new analysis run.

Batch work currently runs in the API process. It is suitable for local
development, but queued work is not durable across an API restart.
