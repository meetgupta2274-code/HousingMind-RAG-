# HousingMind RAG: production restructure plan

Status (24 Dec 2026): **all 6 phases done.** Live on AWS at https://d2sq6rmak1bnhc.cloudfront.net.

This is the plan as written before the work. Where the result differs, the "Outcome" notes say
so. The deployment as built is described in [AWS_DEPLOYMENT_GUIDE.md](AWS_DEPLOYMENT_GUIDE.md).

## 1. Goal

Turn the college project into a production-grade housing RAG system:

- real data, correct numbers, safe, tested, observable;
- runs in Docker anywhere, with ready deploy paths for **Render** and the **AWS free tier**.

There is no prediction model. This stays a question-answering (RAG) system.

## 2. Decisions taken

| Topic | Decision |
|---|---|
| Hosting | Docker, host-agnostic. Deploy guides for Render and AWS free tier. |
| Retrieval | Hybrid: the LLM reads filters from the question, then (a) real statistics over the full data and (b) filtered vector search. |
| Data | Replace the synthetic CSV with a real dataset (see section 3). The loader is pluggable (a column map per dataset). |
| Frontend | React + TypeScript, split into components, streaming answers. Same look. |

## 3. Dataset

**Main choice:** [Housing Prices in Metropolitan Areas of India](https://www.kaggle.com/datasets/ruchi798/housing-prices-in-metropolitan-areas-of-india) (ruchi798).

- License: CC0 (public domain), which is safe for a public production app.
- About 32k real scraped listings across 6 metros: Mumbai, Delhi, Chennai, Hyderabad, Kolkata, Bangalore.
- Fields: price, area, locality, bedrooms, resale, and about 35 amenity flags (9 = not mentioned).
- Data is from 2020. The UI will say so.
- To check after the download: the exact columns, units and row count. The loader validates them and stops on a mismatch.

**Possible add-on later:** [House Price Prediction Challenge](https://www.kaggle.com/datasets/anmolkumar/house-price-prediction-challenge).

- Pan-India, ~29k rows with labels, plus address and lat/long.
- Licensed GPL-2, so it needs a check before public use.

**Rejected:**

- The MagicBricks 50-city set: it has only 6 thin columns, with no locality and no BHK.
- The current synthetic CSV: it is random (price has no link to size, and every city averages ~250 L).

## 4. Target architecture

```
React + TS (Vite)  ──HTTPS, SSE stream──►  FastAPI (async)
                                             │
     1. Query understanding  ── Groq LLM (JSON schema) → {intent, city, locality, bhk, price/area range, amenities}
     2a. Stats (if asked)    ── SQLite file with the full cleaned data → count / avg / median / min / max (parameterised SQL only)
     2b. Search              ── embed question (fastembed, local ONNX) → Qdrant search with payload filters
     3. Answer               ── Groq LLM, grounded prompt with stats + listings, streamed back with sources
```

Why these choices:

- **fastembed (local ONNX)** instead of the HuggingFace API: no rate limits, no outside call per question, ~100 MB of RAM. It fits Render free (512 MB) and Lambda. Other providers can be added behind the same interface.
- **SQLite for statistics**: numbers come from all the rows, not from 5 search hits. It needs no extra service. The LLM never writes SQL. It only fills a validated filter object.
- **Qdrant Cloud free (1 GB)** for vectors in deploys, and a local Qdrant container in docker-compose for development.
- Every provider (embeddings, LLM, vector store) sits behind a small interface, so each can be swapped and replaced by a fake in tests.

> **Outcome:** Qdrant Cloud's free cluster was removed and it asked for a card, so production
> uses **Weaviate Cloud** (free, hybrid BM25 + vector search). Qdrant stays as the local/test
> store behind the same interface (`VECTOR_STORE`).

## 5. New repo layout

```
backend/
  app/
    main.py            app factory, middleware, routers
    core/              config (pydantic-settings), logging (JSON + request id), errors
    api/v1/            routes: query (stream + non-stream), health, ready, meta
    schemas/           request / response / filter models
    services/          query_parser, stats, retrieval, answer, pipeline
    providers/         embeddings (fastembed, hf), llm (groq), vectorstore (qdrant)
    ingest/            CLI: load → validate → clean → SQLite + Qdrant (idempotent)
    datasets/          column maps per dataset
  tests/               unit + API tests with fakes, RAG eval set (questions with known answers)
  pyproject.toml       deps, ruff, mypy, pytest
  Dockerfile
frontend/              Vite + React + TS, components/, api/, hooks/, ESLint, Vitest, Dockerfile (nginx)
data/raw/              dataset CSV (CC0) + data card
deploy/render/         render.yaml blueprint
deploy/aws/            SAM template (Lambda + Web Adapter) + S3/CloudFront guide
docker-compose.yml     api + qdrant + frontend for local dev
.github/workflows/     CI: lint, type-check, tests, build images
docs/                  this plan, architecture, runbook
```

> **Outcome:** there is no `deploy/` folder. AWS is built with Terraform in `infra/terraform`
> (plus IAM policies in `infra/aws/iam` and helpers in `infra/scripts`), and deployed by the
> `deploy` GitHub Actions workflow. No Render blueprint was made (see section 7).

## 6. Production checklist

- **Security**
  - No public ingest endpoint; ingest is a CLI.
  - CORS allowlist.
  - Rate limiting per IP.
  - Question length limit.
  - Secrets only in env / AWS SSM, never in logs.
  - Prompt guard: the data block is marked as untrusted.
- **Reliability**
  - Async clients with timeouts and retries.
  - Clear error responses.
  - Separate `/health` (liveness) and `/ready` (checks Qdrant + SQLite).
  - Zero-downtime re-ingest: a new collection version, then an alias switch.
- **Correctness**
  - Data validation and cleaning: units, duplicates, outliers, the "9 = unknown" flags.
  - Stats come from SQL.
  - The answer prompt is grounded and cites its sources.
  - An eval set checks that the numbers match.
- **Observability**
  - JSON logs with a request id.
  - Timing per stage (parse / stats / search / LLM).
  - Token usage logged.
- **Quality**
  - ruff, mypy, pytest, ESLint, TypeScript strict, Vitest.
  - CI on every push.
- **Config**
  - The LLM model, top-k, limits and providers are all set by env, not hard-coded.

## 7. Deployment targets

**Render**
- Backend: a Docker web service.
- Frontend: a static site.
- Qdrant Cloud free.
- A `render.yaml` blueprint.

**AWS free tier**
- Frontend: S3 + CloudFront (always-free CloudFront).
- Backend: Lambda (container image + Lambda Web Adapter, so FastAPI runs unchanged and streaming works) behind a Function URL or API Gateway. Lambda has an always-free allowance.
- Secrets: SSM Parameter Store.
- The alternative is EC2 t3.micro + docker compose. This is free only on accounts created before 15 Jul 2025; newer accounts use the credit-based Free plan.

> **Outcome:** only AWS was deployed (the image still runs on Render or any Docker host).
> Built with **Terraform** instead of SAM, in **ap-south-1** (the only full region allowed on the
> new account), with CloudFront in front of both S3 and a Lambda function URL (OAC), an MFA-only
> deploy role with a permissions boundary, GitHub OIDC deploys, SSM secrets, and CloudWatch
> alarms. Details: [AWS_DEPLOYMENT_GUIDE.md](AWS_DEPLOYMENT_GUIDE.md).

## 8. Phases (each one ends working, tested, and committed only on OK)

1. Clean-up and skeleton:
   - remove `chroma_db/`, the synthetic CSV and the leftovers;
   - add the new backend package with config, logging, health, CI and docker-compose.
2. Data: real dataset, column map, validation and cleaning, SQLite build, ingest CLI to Qdrant, data card.
3. Retrieval: query parser (LLM → filters), stats service, filtered vector search, grounded answer, SSE streaming.
4. Frontend: TypeScript rebuild, components, streaming, error states, tests.
5. Hardening: rate limits, security headers, eval set, load check, docs.
6. Deploy: Render blueprint, AWS SAM + S3/CloudFront, runbook.
   **Done 24 Dec 2026 as:** AWS with Terraform (CloudFront + S3 + Lambda), OIDC deploy workflow,
   monitoring, runbook and the full deployment guide.
