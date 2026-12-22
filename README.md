# HousingMind 🏠

Ask questions about home prices in six Indian metros in plain English, and get answers built on
**exact statistics over real listings**. Every answer also shows the filters it used and the
homes it is based on.

> *"Which localities in Hyderabad have the cheapest 3 BHK homes?"* → a ranked table of localities
> with median prices, computed over every matching listing, plus a short written answer.

It is a hybrid RAG (retrieval-augmented generation) system:

- an LLM turns the question into **validated filters**, never into SQL;
- **exact numbers** come from SQL over all matching listings;
- **example listings** come from **hybrid search** (BM25 keywords + dense vectors) in
  **Weaviate Cloud**, restricted by the same filters;
- a second LLM call writes a **grounded answer** that cites its listings as [1], [2].

---

## Contents

- [Results](#results)
- [How it works](#how-it-works)
- [Data](#data)
- [Run it locally](#run-it-locally)
- [Configuration](#configuration)
- [API](#api)
- [Testing and evaluation](#testing-and-evaluation)
- [Limits](#limits)
- [Project layout](#project-layout)
- More: [Architecture](docs/ARCHITECTURE.md) · [Runbook](docs/RUNBOOK.md) · [Eval report](backend/eval/report.md) · [Data card](data/raw/metro_india/README.md) · [Plan](docs/PLAN.md)

## Results

| | |
|---|---|
| End-to-end evaluation (real LLMs, Weaviate hybrid search, 15 questions, SQL ground truth) | **15/15**: question understood, numbers exact, answer quotes the right number ([report](backend/eval/report.md)) |
| Vector store | Weaviate Cloud (AWS eu-central-1), 28,159 objects, hybrid BM25 + vector; Qdrant supported as an alternative (`VECTOR_STORE`) |
| Answer time | 0.7–1.5 s end to end when not throttled (measured: parse ~0.6–1 s, stats ~5–10 ms, answer ~0.4–1 s) |
| Tests | 140 backend (pytest) + 31 frontend (Vitest); ruff, mypy strict, ESLint, TypeScript strict |
| HTTP layer | ~1,100 req/s for health/meta, ~600 req/s for cached answers, p95 116 ms, 0 errors (laptop, 20 parallel) |
| Dependencies | 0 known vulnerabilities in shipped code (pip-audit, npm audit); checked in CI |

## How it works

```
Browser (React + TypeScript)
   │  POST /api/v1/query/stream  (Server-Sent Events)
   ▼
FastAPI ── rate limit ── answer cache ──┐ (hit: replay instantly, no LLM)
   │                                    │
   1. Understand   Groq gpt-oss-20b, strict JSON schema → filters
                   (city, locality, BHK, budget, size, resale, amenities, group, sort)
                   validated against the real catalog; rule-based fallback if the LLM is down
   2. Exact stats  SQLite with all 28,159 listings → count, mean, median, quartiles, ₹/sq ft
   3. Examples     fastembed (local ONNX) query vector + Weaviate hybrid search (BM25 + vector,
                   alpha 0.75) with metadata filters, or ordered SQL for "cheapest"
   4. Answer       Groq gpt-oss-120b, grounded prompt, streamed token by token
```

Details and design decisions are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Data

The data is [Housing Prices in Metropolitan Areas of India](https://www.kaggle.com/datasets/ruchi798/housing-prices-in-metropolitan-areas-of-india) (Kaggle, CC0).

- 32,963 scraped sale listings from **2020** in Bangalore, Chennai, Delhi, Hyderabad, Kolkata and Mumbai.
- After versioned cleaning: **28,159 listings**. Cleaning removed 4,559 duplicates and 245 impossible price-per-sq-ft rows.
- Amenity flags marked "not stated" stay *unknown*, never "no".

See the [data card](data/raw/metro_india/README.md).

## Run it locally

You need [uv](https://docs.astral.sh/uv/) (Python 3.12), Node 20+ (22 LTS recommended) and a free [Groq](https://console.groq.com) API key.

**1. Backend and data**

```powershell
cd backend
copy .env.example .env        # then set GROQ_API_KEY, WEAVIATE_URL, WEAVIATE_API_KEY in .env
uv sync
uv run python -m app.ingest build-db                    # raw CSVs -> cleaned SQLite stats DB (~30 s)
uv run python -m app.ingest index --dry-run             # read-only: what would be loaded where
uv run python -m app.ingest index                       # embeddings -> Weaviate (skips if up to date)
uv run uvicorn app.main:app --reload                    # http://localhost:8000/docs
```

The index step embeds all listings on the CPU (slow on a laptop). If you already have the vectors
in a local Qdrant store, add `--reuse-vectors path:../data/processed/qdrant_local` to copy them
instead (about 2 minutes for all 28,159).

**2. Frontend**

```powershell
cd frontend
npm install
npm run dev                                             # http://localhost:5173
```

**With Docker instead:** `docker compose up --build` runs the API with a local Qdrant
(`VECTOR_STORE=qdrant`). Fill it once with `docker compose run --rm api python -m app.ingest index`.

## Configuration

All settings are environment variables. Full lists: [backend/.env.example](backend/.env.example), [frontend/.env.example](frontend/.env.example).

| Variable | Default | Meaning |
|---|---|---|
| `GROQ_API_KEY` | – | Needed to answer questions. Without it the API starts and returns 503 for questions. |
| `VECTOR_STORE` | `qdrant` | `weaviate` (Weaviate Cloud, hybrid BM25 + vector) or `qdrant` (dense vector) |
| `WEAVIATE_URL` / `WEAVIATE_API_KEY` | – | Weaviate Cloud REST endpoint and API key |
| `HYBRID_ALPHA` | 0.75 | Weaviate hybrid mix: 1.0 = vectors only, 0.0 = BM25 keywords only |
| `QDRANT_URL` / `QDRANT_API_KEY` | – | Qdrant Cloud or server URL; `path:<dir>` for embedded; `:memory:` for tests. |
| `CORS_ORIGINS` | `http://localhost:5173` | Exact frontend origins, comma-separated (`*` is refused). |
| `LLM_PARSER_MODEL` / `LLM_ANSWER_MODEL` | `openai/gpt-oss-20b` / `openai/gpt-oss-120b` | Groq models. |
| `RATE_LIMIT_PER_MINUTE` / `RATE_LIMIT_BURST` | 12 / 6 | Per client IP (0 turns it off). |
| `GLOBAL_RATE_LIMIT_PER_MINUTE` | 30 | All clients together; protects the LLM quota. |
| `TRUSTED_PROXY_HOPS` | 0 | Set to 1 behind Render, CloudFront or API Gateway, so client IPs come from `X-Forwarded-For` safely. |
| `ANSWER_CACHE_SIZE` / `ANSWER_CACHE_TTL_S` | 500 / 21600 | Cache of finished answers (0 turns it off). |
| `VITE_API_URL` (frontend) | `http://localhost:8000` | Backend origin, baked into the build. |

## API

Interactive docs are at `/docs`.

| Method | Path | |
|---|---|---|
| POST | `/api/v1/query/stream` | Answer as Server-Sent Events: `filters`, `stats`, `sources`, `token`…, `done` (or `error`) |
| POST | `/api/v1/query` | The same answer as one JSON response |
| GET | `/api/v1/meta` | Data coverage: cities, counts, amenities, example questions |
| GET, HEAD | `/health` | Liveness (for uptime monitors) |
| GET | `/ready` | Readiness: stats DB, vector store, data version match, LLM key; 503 if any fails |

Errors always have the same shape, `{"error": {"code", "message", "request_id"}}`, and every
response carries an `X-Request-ID` header that matches the server logs.

## Testing and evaluation

```powershell
cd backend
uv run pytest                                  # unit + API tests (fake LLM, in-memory Qdrant)
uv run ruff check app tests; uv run mypy       # lint, types
uv run python -m app.evaluation                # end-to-end eval with real LLMs -> eval/report.md
uv run python -m app.evaluation.load data      # load check: stats + search (no LLM)
cd ../frontend
npm test; npm run lint; npm run typecheck
```

## Limits

- **The data is from 2020.** Answers say so. Prices are asking prices, not sale prices.
- **Amenity data is sparse:** 73% of listings state no amenities (Kolkata 99%). Questions about amenities say when the data cannot confirm one.
- **The Groq free tier** allows about 8,000 tokens per minute per model. A fresh answer uses about 3,500, so expect **about 3 fresh answers per minute**; beyond that answers slow down while the SDK waits. Repeated questions come from the cache and are free. A paid Groq tier removes this limit.
- **Weaviate's free tier** allows one collection (a re-index replaces the data in place, with a
  short downtime) and suspends a database after 7 days without use. An uptime monitor that calls
  `/ready` every few minutes keeps it awake.
- **Rate limits and the cache are kept in memory** in each instance, which is right for one instance. With several instances, use a shared store such as Redis.

## Project layout

```
backend/   FastAPI app (app/), ingest CLI (app/ingest), evaluation (app/evaluation, eval/), tests
frontend/  React + TypeScript (src/api, hooks, components), Vitest tests, nginx Docker image
data/raw/  source CSVs + data card (processed files are rebuilt, not committed)
docs/      architecture, runbook, plan
.github/   CI (lint, types, tests, audits, Docker build + smoke test), Dependabot
```

MIT License.
