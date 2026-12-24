# Architecture

## Components

```
                ┌─────── frontend (React + TypeScript; nginx locally, S3 + CloudFront on AWS) ────────┐
                │ useMeta → GET /api/v1/meta        useChat → POST /api/v1/query/stream (SSE parser)   │
                └──────────────────────────────────────────┬──────────────────────────────────────────┘
                                                           │ HTTPS
┌──────────────────────────────── backend (FastAPI, one process) ──────────────────────────────────────┐
│ middleware: request id + access log · security headers · body size limit · CORS allowlist              │
│ guards:     rate limit (per IP + global) · concurrency gate                                            │
│                                                                                                        │
│ QueryPipeline ── AnswerCache (LRU, keyed by dataset version + normalised question)                     │
│   1 QueryParser ──── LLM (Groq, strict JSON schema) ─┐  fallback: rules parser                         │
│                      sanitize() against Catalog ◄────┘  resolve_localities()                           │
│   2 StatsService ─── SQLite (read-only) ── count / mean / median / quartiles / groups                  │
│   3 RetrievalService ─ fastembed (ONNX, in process) → vector store with metadata filters               │
│                      Weaviate Cloud: hybrid BM25 + vector · Qdrant: dense vector (VECTOR_STORE)         │
│                      or ordered SQL for "cheapest / biggest"                                           │
│   4 build_messages → LLM stream (Groq) → tokens                                                        │
└────────────────────────────────────────────────────────────────────────────────────────────────────────┘
          ▲ read-only                               ▲ alias "housing_listings"
          │                                         │
   data/processed/<dataset>.sqlite        Weaviate collection HousingListing (version in its description)
                                          or Qdrant collection housing_listings__<data version>__<model>
          ▲                                         ▲
          └──────────── ingest CLI (offline) ───────┘
                 raw CSVs → load + validate → clean (versioned rules) → SQLite → embed → vector store
```

## The request flow

1. **Guards.** The client IP comes from a header only a trusted proxy can set
   (`CLIENT_IP_HEADER`; on AWS CloudFront's `CloudFront-Viewer-Address`), else from
   `X-Forwarded-For` using only the hops written by trusted proxies, so it can't be spoofed.
   Then a token-bucket check runs per IP and globally, and the request waits for a free
   concurrency slot. Failures return 429 with `Retry-After`, or 503.
2. **Cache.** If the same question (after normalising case and punctuation) was answered for this
   dataset version, the recorded events are replayed without any LLM call.
3. **Parse.**
   - `gpt-oss-20b` fills a strict JSON schema whose enums are the real cities and amenity keys.
   - `sanitize()` then drops anything outside the catalog, treats `0` as "not set", and
     de-duplicates.
   - `resolve_localities()` maps names to known `(city, locality)` pairs: exact match, then
     prefix or suffix ("Whitefield", "Gurgaon"), then a fuzzy match.
   - If the LLM fails or returns bad output, a deterministic rules parser is used instead.
4. **Out of scope** (other cities, rent, unrelated questions or injection attempts) gets a fixed
   reply. The answer model is never called.
5. **Stats** are computed over *every* matching listing with parameterised SQL. If the filters
   match nothing only because no listing records an amenity, that amenity filter is dropped,
   and the answer says the data cannot confirm it.
6. **Examples**:
   - for a ranking question (cheapest, biggest), an ordered SQL lookup;
   - otherwise, a vector search restricted by the same filters;
   - none for pure group comparisons.
7. **Answer.** `gpt-oss-120b` gets three marked blocks (filters, statistics, numbered listings).
   It must take numbers from the statistics, cite listings as [n], name only localities that
   appear in the data, and treat the question as data. Tokens stream back over SSE.

## Design decisions

| Decision | Why | Trade-off |
|---|---|---|
| Hybrid: LLM → filters → SQL stats + vector search | Averages from 5 search hits are wrong; SQL over all rows is exact | Needs a schema the LLM can fill; questions outside the schema get less precise answers |
| LLM never writes SQL | No injection path into the database; output is validated against an enum schema | Less flexible than text-to-SQL |
| SQLite for statistics | 5 MB, in-process, read-only, rebuilt deterministically from the CSVs; no extra service | Single-writer, but the app only reads |
| fastembed (ONNX) in process | No per-question network call or rate limit; ~100 MB RAM; the model is baked into the image | CPU embedding during ingest is slow on a laptop (~20 min) |
| Weaviate Cloud with hybrid search (BM25 + vector, relative-score fusion, alpha 0.75) | Keywords catch exact and rare words (locality names, "golf"); vectors catch meaning; free managed service with no card | One collection on the free tier: re-index replaces the data in place; suspended after 7 idle days |
| Vector store behind one interface (`VECTOR_STORE`) | Weaviate in the cloud, Qdrant for local dev and tests; the API and ingest code don't change | Two implementations to keep in step |
| Qdrant behind an alias, with versioned collections | Re-index without downtime; atomic switch; one version kept for rollback | Two copies exist during a switch |
| Dataset version = hash(raw files + cleaning version) | Stats DB and index provably match (`/ready` checks this); the cache key changes on re-index | Any change to the raw files needs a re-index |
| In-memory rate limit and cache | No extra infrastructure; right for one instance | Per instance (on Lambda, per concurrent instance); use Redis or WAF rate rules if scaling out |
| Dataset fingerprint normalises line endings | The index is built on Windows (CRLF) and the stats DB on Linux CI (LF); the same data must get the same version | None |
| Pure-ASGI middleware | Works with streamed responses (BaseHTTPMiddleware buffers) | Slightly more code |
| SSE over `fetch` | POST body plus streaming; works through proxies; a simple parser | `EventSource` can't POST, so the stream is parsed by hand |

## Failure modes

| Failure | Behaviour |
|---|---|
| LLM parse fails or returns invalid output | Rules parser; the answer is still grounded; `filters.parser = "rules"`; not cached |
| LLM rate limited (429) | The SDK retries with backoff, then the client gets 429 "busy" with a retry button |
| Vector store or stats DB missing at startup | `/health` stays 200; `/ready` 503 with the cause; questions 503 |
| Stats DB and index from different data versions | `/ready` → `data_version: false` |
| Client disconnects during a stream | The generator stops; the concurrency slot is released in `finally` |
| Oversized body | 413 before the app reads it |
| Render bug in the UI | ErrorBoundary shows a reload screen |

## Production deployment (AWS)

The same image runs locally (Docker) and on AWS. On AWS (ap-south-1, Free plan):

```
Browser ─HTTPS─► CloudFront ─┬─ /                    ─► S3 (React build, private, OAC)
                              └─ /api/*, /health, /ready ─► Lambda function URL
                                                             (IAM auth, OAC-signed, response streaming)
                                                             └─ container from ECR: FastAPI + Lambda Web Adapter
                                                                ├─ stats DB + embedding model inside the image
                                                                ├─ secrets from SSM Parameter Store
                                                                └─ Weaviate Cloud, Groq
EventBridge Scheduler ─hourly─► GET /ready     CloudWatch logs ─► metric filters ─► 5 alarms ─► SNS email
GitHub Actions ─OIDC─► ECR push, Lambda update, S3 upload, CloudFront refresh      Terraform ─► everything
```

| Decision | Why | Trade-off |
|---|---|---|
| Lambda container behind a function URL, not a server | Pay per request (free allowance), no servers to patch, response streaming for SSE | Cold starts (model + Weaviate connect); 60 s request limit through CloudFront |
| One CloudFront origin for site and API | No CORS; one HTTPS address; edge caching for the static site | API paths must be routed (`/api/*`, `/health`, `/ready`) |
| OAC on S3 and on the function URL | Bucket stays private; only CloudFront can call the API | The browser must send the SHA-256 of POST bodies (`x-amz-content-sha256`) |
| Stats DB baked into the image, vectors in Weaviate | The image is self-contained and read-only; the data version check ties both together | A data change needs a new image and a re-index |
| Terraform with a permissions boundary on every role | Reviewable infrastructure; the deploy role cannot create a role stronger than the boundary | Four IAM objects are created once by the account owner |

Step-by-step build, security model, monitoring and operations: [AWS_DEPLOYMENT_GUIDE.md](AWS_DEPLOYMENT_GUIDE.md).
