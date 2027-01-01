# Feedback Summarizer (Render)

FastAPI service behind the ALX Feedback Engine dashboard. Protected by a shared secret (`X-API-Secret`).

| Endpoint | Who calls it | What it does |
|---|---|---|
| `POST /summarize` | dashboard "Summarize" button | reads the written answers for one view, asks the AI for themes, saves them |
| `GET /collect-zoom-data` | GitHub Actions, hourly | turns finished Zoom events into `survey_events` rows |
| `POST /generate-headlines` | GitHub Actions, Mondays | writes the weekly "Learner voices" ticker headlines (`?force=true`, `?program=AiCE` optional) |
| `GET /health` | anyone | health check |

Scheduled calls are defined in `.github/workflows/scheduled-jobs.yml`.
Needs one GitHub secret: `INTERNAL_API_SECRET` (same value as on Render).

## Render environment variables
`SUPABASE_URL`, `SUPABASE_SERVICE_ROLE_KEY`, `INTERNAL_API_SECRET`, `GROQ_API_KEY` (and optional `GROQ_MODELS`, `HF_API_KEY`, `HF_MODEL`),
`ZOOM_ACCOUNT_ID`, `ZOOM_CLIENT_ID`, `ZOOM_CLIENT_SECRET`.
