# HousingMind 🏠

[![backend CI](https://github.com/meetgupta2274-code/HousingMind-RAG-/actions/workflows/backend.yml/badge.svg?branch=main)](https://github.com/meetgupta2274-code/HousingMind-RAG-/actions/workflows/backend.yml)
[![frontend CI](https://github.com/meetgupta2274-code/HousingMind-RAG-/actions/workflows/frontend.yml/badge.svg?branch=main)](https://github.com/meetgupta2274-code/HousingMind-RAG-/actions/workflows/frontend.yml)
[![deploy](https://github.com/meetgupta2274-code/HousingMind-RAG-/actions/workflows/deploy.yml/badge.svg)](https://github.com/meetgupta2274-code/HousingMind-RAG-/actions/workflows/deploy.yml)
[![live demo](https://img.shields.io/badge/live%20demo-AWS%20CloudFront-2ea44f)](https://d2sq6rmak1bnhc.cloudfront.net)
[![license: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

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

**Live demo:** https://d2sq6rmak1bnhc.cloudfront.net (CloudFront + S3 + Lambda container in
ap-south-1, built with Terraform and deployed by GitHub Actions over OIDC; see the
[deployment guide](docs/AWS_DEPLOYMENT_GUIDE.md)).

> The demo runs on the AWS Free plan, which ends in **June 2027**. After that the live site is
> retired; the Terraform code and the guide recreate it in any AWS account.

![An answer: the question, the filters it used, and the grounded answer](docs/images/answer.jpg)

---

## Contents

- [Results](#results)
- [Tech stack](#tech-stack)
- [Screenshots](#screenshots)
- [How it works](#how-it-works)
- [Data](#data)
- [Run it locally](#run-it-locally)
- [Configuration](#configuration)
- [API](#api)
- [Testing and evaluation](#testing-and-evaluation)
- [Deployment (AWS)](#deployment-aws)
- [Limits](#limits)
- [Project layout](#project-layout)
- More: [System design](docs/SYSTEM_DESIGN.md) · [Architecture](docs/ARCHITECTURE.md) · [AWS deployment guide](docs/AWS_DEPLOYMENT_GUIDE.md) · [Runbook](docs/RUNBOOK.md) · [Eval report](backend/eval/report.md) · [Data card](data/raw/metro_india/README.md) · [Plan](docs/PLAN.md)

## Results

| | |
|---|---|
| End-to-end evaluation (real LLMs, Weaviate hybrid search, 15 questions, SQL ground truth) | **15/15**: question understood, numbers exact, answer quotes the right number ([report](backend/eval/report.md)) |
| Vector store | Weaviate Cloud (AWS eu-central-1), 28,159 objects, hybrid BM25 + vector; Qdrant supported as an alternative (`VECTOR_STORE`) |
| Answer time | 0.7–1.5 s end to end when not throttled (measured: parse ~0.6–1 s, stats ~5–10 ms, answer ~0.4–1 s); on AWS through CloudFront: first byte 0.39 s, full streamed answer 1.5 s |
| Deployment | AWS Free plan: CloudFront → S3 (site) + Lambda function URL (API, response streaming); Terraform; OIDC CI/CD; SSM secrets; CloudWatch alarms |
| Tests | 172 backend (pytest) + 35 frontend (Vitest); ruff, mypy strict, ESLint, TypeScript strict |
| HTTP layer | ~1,100 req/s for health/meta, ~600 req/s for cached answers, p95 116 ms, 0 errors (laptop, 20 parallel) |
| Dependencies | 0 known vulnerabilities in shipped code (pip-audit, npm audit); checked in CI |

## Tech stack

| Area | Technology |
|---|---|
| Backend | Python 3.12, FastAPI, Pydantic v2, uvicorn, Server-Sent Events, uv |
| Retrieval | Weaviate Cloud (hybrid BM25 + vector search), fastembed `BAAI/bge-small-en-v1.5` (local ONNX), SQLite for exact statistics; Qdrant as an alternative store |
| LLMs | Groq: `gpt-oss-20b` (question → filters, strict JSON schema), `gpt-oss-120b` (grounded answer, streamed) |
| Frontend | React 19, TypeScript (strict), Vite, react-markdown |
| AWS | CloudFront, S3, Lambda (container image, response streaming, Lambda Web Adapter), ECR, SSM Parameter Store, IAM (MFA role, permissions boundary, GitHub OIDC), CloudWatch, SNS, EventBridge Scheduler |
| Infrastructure as Code | Terraform (S3 state with native locking) |
| CI/CD and quality | GitHub Actions, Docker, pytest, Vitest, ruff, mypy (strict), ESLint, pip-audit, npm audit, Dependabot |

## Screenshots

| Start page | Statistics and the listings behind an answer |
|---|---|
| ![Start page with dataset coverage and example questions](docs/images/home.jpg) | ![Statistics cards and the cited source listings](docs/images/sources.jpg) |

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

Details and design decisions are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). The full
system design (requirements, data flow, trade-offs, security, scaling, interview Q&A) is in
[docs/SYSTEM_DESIGN.md](docs/SYSTEM_DESIGN.md).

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
| `TRUSTED_PROXY_HOPS` | 0 | Set to 1 behind one proxy (Render, API Gateway), so client IPs come from `X-Forwarded-For` safely. |
| `CLIENT_IP_HEADER` | – | A header only a trusted proxy sets, holding `ip:port`; wins over `X-Forwarded-For`. AWS: `CloudFront-Viewer-Address`. |
| `SSM_PARAMETER_PATH` | – | On AWS: load secrets from SSM Parameter Store under this path (e.g. `/housingmind/prod/`) at startup. |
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

## Deployment (AWS)

```
Browser ─► CloudFront ─┬─► S3 (React build, private)
                       └─► /api/*, /health, /ready ─► Lambda function URL (IAM auth, streaming)
                                                        └─ FastAPI on the Lambda Web Adapter
                                                           ├─ Weaviate Cloud, Groq
                                                           └─ secrets from SSM Parameter Store
```

- Infrastructure: Terraform in [`infra/terraform`](infra/terraform) (state in S3 with a lock file).
- Deploys: Actions → **deploy** (manual; OIDC role, no stored keys) builds the image, updates
  Lambda, uploads the site, refreshes CloudFront, and smoke-tests through CloudFront.
- Access: an MFA-protected deploy role; every role Terraform creates carries a permissions boundary.
- Monitoring: hourly `/ready` check (also keeps Weaviate awake), 5 CloudWatch alarms → email.
- Everything, step by step and with the reason for each choice: [docs/AWS_DEPLOYMENT_GUIDE.md](docs/AWS_DEPLOYMENT_GUIDE.md).

## Limits

- **The data is from 2020.** Answers say so. Prices are asking prices, not sale prices.
- **Amenity data is sparse:** 73% of listings state no amenities (Kolkata 99%). Questions about amenities say when the data cannot confirm one.
- **The Groq free tier** allows about 8,000 tokens per minute per model. A fresh answer uses about 3,500, so expect **about 3 fresh answers per minute**; beyond that answers slow down while the SDK waits. Repeated questions come from the cache and are free. A paid Groq tier removes this limit.
- **Weaviate's free tier** allows one collection (a re-index replaces the data in place, with a
  short downtime) and suspends a database after 7 days without use. On AWS the hourly `/ready`
  check keeps it awake.
- **Rate limits and the cache are kept in memory** in each instance, which is right for one instance. On Lambda every concurrent request may get its own instance, so the limits apply per instance; the Groq quota still caps the cost. For real traffic, use a shared store such as Redis or WAF rate rules at CloudFront.

## Project layout

```
backend/   FastAPI app (app/), ingest CLI (app/ingest), evaluation (app/evaluation, eval/), tests
frontend/  React + TypeScript (src/api, hooks, components), Vitest tests, nginx Docker image
data/raw/  source CSVs + data card (processed files are rebuilt, not committed)
infra/     Terraform (bootstrap + prod), IAM policies, PowerShell helpers (tf.ps1, set-secrets.ps1)
docs/      architecture, AWS deployment guide + setup log, runbook, plan
.github/   CI (lint, types, tests, audits, Docker build + Lambda-style smoke test), deploy, Dependabot
```

MIT License.
