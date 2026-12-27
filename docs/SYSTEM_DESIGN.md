# HousingMind: System Design

This document explains HousingMind the way a system design interview expects: the problem, the
requirements, the architecture, how a request moves through it, the data, the design decisions
and their trade-offs, security, reliability, performance, and how it would scale.

It is written for someone new to system design. Section 1 explains the basic ideas first; every
later section uses them.

Every number and setting here was checked against the code, the Terraform files and the
measurements in the repository (27 Dec 2026). Where something was not measured, the text says so.

## Contents

1. [System design basics (read this first)](#1-system-design-basics-read-this-first)
2. [The problem](#2-the-problem)
3. [Requirements](#3-requirements)
4. [Back-of-the-envelope numbers](#4-back-of-the-envelope-numbers)
5. [High-level architecture](#5-high-level-architecture)
6. [API design](#6-api-design)
7. [Data model](#7-data-model)
8. [The request flow, step by step](#8-the-request-flow-step-by-step)
9. [The offline data pipeline](#9-the-offline-data-pipeline)
10. [Key design decisions and trade-offs](#10-key-design-decisions-and-trade-offs)
11. [Deployment architecture on AWS](#11-deployment-architecture-on-aws)
12. [Security](#12-security)
13. [Reliability and failure handling](#13-reliability-and-failure-handling)
14. [Observability](#14-observability)
15. [Performance](#15-performance)
16. [Scalability: limits today and how to grow](#16-scalability-limits-today-and-how-to-grow)
17. [CI/CD and testing](#17-cicd-and-testing)
18. [Cost](#18-cost)
19. [Interview questions and answers](#19-interview-questions-and-answers)
20. [Numbers to remember](#20-numbers-to-remember)

---

## 1. System design basics (read this first)

System design is the skill of deciding **which parts a software system has, how they talk to
each other, and why**. An interviewer wants to hear the reasons and the trade-offs, not only the
names of tools.

### The words you will use

| Term | Simple meaning | Where it appears in HousingMind |
|---|---|---|
| **Client / server** | The client (browser) asks; the server answers. | React app in the browser; FastAPI on AWS Lambda |
| **API** | The agreed set of URLs and messages between client and server. | `POST /api/v1/query/stream`, `GET /ready` ... |
| **Latency** | How long one request takes. | First byte 0.39 s, full answer 1.5 s |
| **Throughput** | How many requests per second the system can handle. | Limited mainly by the LLM quota |
| **Scalability** | Handling more load by adding resources. | Lambda adds instances automatically |
| **Availability** | The share of time the system works. | Health checks, alarms, graceful failure |
| **Stateless service** | The server keeps no user data between requests, so any copy can serve any request. | The API is stateless; data lives in SQLite (read-only) and Weaviate |
| **Cache** | Keep a finished result to reuse it instead of computing it again. | Answer cache (repeated questions skip the LLM); CloudFront caches the website files |
| **CDN** | Servers around the world that hold copies of files close to users. | Amazon CloudFront |
| **Rate limiting** | Refuse requests above a set speed, to stop abuse and protect costs. | Token buckets per IP and globally |
| **Load shedding / back-pressure** | When busy, refuse quickly instead of getting slow for everyone. | Concurrency gate: wait up to 5 s, then refuse (matters when one process serves many requests) |
| **Serverless** | You give the cloud your code; it runs it on demand and you pay per use. No server to manage. | AWS Lambda |
| **Cold start** | The first request to a new serverless instance waits while the instance starts. | Lambda loads the model and connects to Weaviate |
| **Database index** | A structure that makes searching fast. | SQLite indexes on city + bedrooms, city + locality and price; Weaviate's vector (HNSW) and BM25 indexes |
| **Embedding / vector** | A list of numbers that represents the meaning of a text. Similar meanings give close vectors. | 384 numbers per listing (`bge-small-en-v1.5`) |
| **Vector database** | A database that finds the closest vectors quickly. | Weaviate Cloud |
| **BM25** | Classic keyword search: scores documents by matching words, rare words count more. | Part of Weaviate hybrid search |
| **Hybrid search** | Combine keyword search and vector search in one ranking. | Weaviate, alpha 0.75 |
| **RAG** | Retrieval-augmented generation: fetch real data first, then let the LLM write an answer from that data only. | The whole query pipeline |
| **Streaming** | Send the answer in pieces as it is produced, not all at the end. | Server-Sent Events (SSE) |
| **Health check** | An endpoint that says whether the service is alive or ready. | `/health` (alive), `/ready` (all dependencies OK) |
| **Observability** | Being able to see what the system is doing: logs, metrics, alerts. | JSON logs, request IDs, CloudWatch alarms |
| **Infrastructure as Code (IaC)** | Cloud resources described in code files, so they can be reviewed and rebuilt. | Terraform |
| **CI/CD** | Continuous integration (test every change) and continuous delivery (deploy by a pipeline). | GitHub Actions |
| **Least privilege** | Give each part only the permissions it needs. | Small IAM roles with a permissions boundary |
| **Single point of failure** | One part whose failure stops everything. | Discussed in section 16 |

### How to answer a system design question

Interviewers expect this order. This document follows it.

1. **Clarify the problem and requirements** (what it must do, how fast, for how many users).
2. **Estimate the numbers** (data size, requests, costs).
3. **Draw the high-level design** (the main boxes and arrows).
4. **Go deep on the important parts** (here: the query pipeline and the data).
5. **Discuss trade-offs, failures, security and scaling.**

---

## 2. The problem

People want to ask about home prices in plain English, for example:

> *"Which localities in Hyderabad have the cheapest 3 BHK homes?"*
> *"What is the median price of a 2 BHK in Chennai?"*

They need **correct numbers**, the **real listings** behind the answer, and a **short written
answer**. The data is 28,159 cleaned sale listings from 2020 in six Indian metros (Bangalore,
Chennai, Delhi, Hyderabad, Kolkata, Mumbai), from a public Kaggle dataset.

### Why a normal chatbot or a normal RAG is not enough

- **An LLM alone** does not know these listings and may invent numbers.
- **A normal RAG** retrieves only the top few documents (for example 6). A median over 2,000
  matching homes cannot be computed from 6 of them. LLMs are also unreliable at arithmetic over
  many rows.

So HousingMind splits the work: **the LLM understands and writes; the database counts; search
finds examples.** This is the central design idea (section 10).

---

## 3. Requirements

### Functional requirements (what it does)

1. Accept a question in plain English.
2. Understand it as filters: city, locality, bedrooms (BHK), budget, size, new or resale,
   amenities, grouping (by city, locality or BHK) and sorting (cheapest, most expensive, biggest).
3. Compute **exact statistics** over every matching listing: count, mean, median, 25th and 75th
   percentile, minimum, maximum, price per sq ft.
4. Show **example listings** that match.
5. Write a short answer that uses only those facts and cites listings as [1], [2].
6. Say clearly when a question is outside the data (another city, rent, unrelated topics).
7. Show the user which filters were applied, so the answer can be checked.

### Non-functional requirements (how well it does it)

| Requirement | Target | How it is met |
|---|---|---|
| **Correctness** | Numbers must be exact | SQL over all matching rows; the LLM never does the maths |
| **Latency** | First words in about 1 s | Streaming (SSE); fast parser model; stats in milliseconds |
| **Security** | No injection, no leaked keys, no open admin access | Validated filters (no LLM-written SQL), secrets in SSM, IAM least privilege |
| **Availability** | Fail softly, never crash on a bad dependency | Rules-parser fallback, readiness checks, clear error messages |
| **Cost** | Run on the AWS Free plan | Serverless (pay per request), free tiers for Weaviate and Groq |
| **Operability** | Easy to deploy, monitor and rebuild | Terraform, one-click GitHub Actions deploy, alarms by email |

### Out of scope (stated on purpose)

- User accounts, saved searches, payments.
- Live or current prices (the data is from 2020 and the answers say so).
- High traffic: the LLM free tier allows only a few fresh answers per minute (section 16).

Saying what is out of scope is a good habit in interviews: it shows you thought about limits.

---

## 4. Back-of-the-envelope numbers

Interviewers like quick estimates. These are HousingMind's real numbers.

| Item | Number | Note |
|---|---|---|
| Raw rows | 32,963 | Kaggle CSVs, six cities |
| Clean rows | 28,159 | 4,559 duplicates and 245 impossible rows removed |
| SQLite stats DB | about 5 MB | Fits inside the container image |
| Vector size | 384 numbers × 4 bytes = 1,536 bytes | Per listing |
| All vectors | about 43 MB of raw vector data | 28,159 × 1,536 bytes (Weaviate stores more for its index) |
| Container image | 231 MB compressed | Includes Python, the model and the stats DB |
| Tokens per fresh answer | about 3,500 | Two LLM calls |
| LLM free-tier limit | about 8,000 tokens per minute per model | So about 3 fresh answers per minute |
| Example listings per answer | 6 | `RETRIEVAL_TOP_K` |
| Request body limit | 8 KB | Bigger bodies get 413 |

**What this tells you:** the data is small (it fits in memory and in one image), so storage is
not the problem. The real bottleneck is the **LLM rate limit**. That is why the answer cache and
the global rate limit exist.

---

## 5. High-level architecture

```
                         ┌──────────────────────────────────────────────┐
  User's browser ──HTTPS──►  Amazon CloudFront (CDN, one domain, HTTPS)  │
  (React + TypeScript)   └───────┬───────────────────────────┬──────────┘
                                 │ "/" and site files         │ /api/*, /health, /ready
                                 ▼                            ▼
                     ┌────────────────────┐      ┌──────────────────────────────────┐
                     │ Amazon S3 (private)│      │ AWS Lambda (function URL, IAM)    │
                     │ React build files  │      │  container: FastAPI + Web Adapter │
                     └────────────────────┘      │  ├─ SQLite stats DB (in image)    │
                                                 │  ├─ fastembed model (in image)    │
                                                 │  └─ answer cache, rate limits     │
                                                 └───┬───────────┬─────────────┬────┘
                                                     │           │             │
                                          ┌──────────▼───┐ ┌─────▼──────┐ ┌────▼──────────┐
                                          │Weaviate Cloud│ │ Groq LLMs  │ │ SSM Parameter │
                                          │hybrid search │ │ 20b + 120b │ │ Store secrets │
                                          └──────────────┘ └────────────┘ └───────────────┘

  Around it:  EventBridge Scheduler (hourly /ready)  ·  CloudWatch logs + 5 alarms → SNS email
              Terraform (builds everything)  ·  GitHub Actions + OIDC (tests and deploys)
```

### The components and their jobs

| Component | Job | Technology |
|---|---|---|
| Frontend | Chat screen; shows filters, stats cards, source cards and the streamed answer | React 19, TypeScript, Vite |
| CDN / entry point | One HTTPS address for site and API; caches site files; adds security headers | Amazon CloudFront |
| Static hosting | Stores the built website files | Amazon S3 (private) |
| API | Runs the query pipeline | Python 3.12, FastAPI, on AWS Lambda (container) |
| Query parser | Question → validated filters | Groq `gpt-oss-20b` with a strict JSON schema; rules parser as fallback |
| Stats engine | Exact numbers over all matching rows | SQLite (read-only) |
| Embedder | Question → vector | fastembed `BAAI/bge-small-en-v1.5` (ONNX, runs on the CPU inside the API) |
| Vector search | Find example listings | Weaviate Cloud, hybrid BM25 + vector |
| Answer writer | Grounded answer, streamed | Groq `gpt-oss-120b` |
| Secrets | API keys for Groq and Weaviate | AWS SSM Parameter Store (encrypted) |
| Monitoring | Logs, metrics, alarms, hourly check | CloudWatch, SNS, EventBridge Scheduler |
| Infrastructure | Every AWS resource as code | Terraform |
| Pipeline | Lint, type-check, test, audit, build, deploy | GitHub Actions, Docker |

Two parts of the system run at different times:

- **Online (request time):** browser → CloudFront → Lambda → SQLite, Weaviate, Groq.
- **Offline (data time):** the ingest command cleans the CSVs, builds the SQLite DB and loads
  the vectors into Weaviate. It runs only when the data changes (section 9).

---

## 6. API design

| Method | Path | Purpose |
|---|---|---|
| POST | `/api/v1/query/stream` | Answer as a stream of Server-Sent Events (used by the website) |
| POST | `/api/v1/query` | The same answer as one JSON response |
| GET | `/api/v1/meta` | Data coverage: cities, counts, amenities, example questions |
| GET, HEAD | `/health` | Liveness: the process is running |
| GET | `/ready` | Readiness: stats DB, vector store, data versions match, LLM key present; 503 if any fails |

### The stream

The streaming endpoint sends named events in a fixed order:

```
event: filters   → the filters actually applied (shown as chips)
event: stats     → the exact statistics (shown as cards)
event: sources   → the example listings (shown as cards)
event: token     → a piece of the answer text   (many of these)
event: done      → timings, token usage, request id
event: error     → instead of done, if something fails
```

The user sees the numbers first, then watches the answer being written. This makes the app feel
fast even though the answer model needs about a second.

**Why SSE and not WebSockets?** The communication is one-way (server to browser) for each
question. SSE is plain HTTP, works through CDNs and proxies, and needs no extra protocol.
WebSockets are for two-way, long-lived connections, which this app does not need. The browser
cannot send a POST body with the built-in `EventSource`, so the frontend reads the stream with
`fetch` and a small parser of its own.

### Errors

Every error has the same shape, and every response carries an `X-Request-ID` header that also
appears in the server logs:

```json
{"error": {"code": "rate_limited", "message": "Too many questions. Please wait a moment.", "request_id": "..."}}
```

| Status | Meaning |
|---|---|
| 413 | Request body bigger than 8 KB |
| 422 | Invalid request (for example an empty question) |
| 429 | Rate limited. From the app's own rate limit (`rate_limited`) it carries a `Retry-After` header; when the LLM provider is rate-limited (`llm_rate_limited`) it does not |
| 502 | The LLM service failed |
| 503 | A dependency is not available, or the service is too busy |

On the streaming endpoint, errors that happen **before** the stream starts (rate limit, service
not ready) are normal HTTP errors as above. Errors that happen **after** it starts (for example
the answer LLM fails) cannot change the HTTP status any more (it is already 200), so they arrive
as an `error` event with the same `code`, `message` and `request_id`.

---

## 7. Data model

### One listing

| Field | Type | Example |
|---|---|---|
| `listing_id` | text (16-character hash of city, locality, price, area, bedrooms) | `3f9a...` |
| `city` | text | `Mumbai` |
| `locality` | text | `Powai` |
| `price_inr` | integer | `14300000` |
| `area_sqft` | integer | `1050` |
| `price_per_sqft` | integer | `13619` |
| `bedrooms` | integer | `2` |
| `resale` | true / false | `true` |
| amenities | yes / no / **unknown** for each of the amenity flags (gym, lift, swimming pool ...) | `gym = yes` |

"Unknown" is kept on purpose. 73% of listings state no amenities, and treating "not stated" as
"no" would give wrong answers.

### Where the data lives (two stores, one source)

| Store | What it holds | Why |
|---|---|---|
| **SQLite** (`listings` table, about 5 MB) | Every clean listing with all fields | Exact filtering and statistics; read-only; ships inside the container image |
| **Weaviate** (collection `HousingListing`) | The same listings: a vector plus the fields as properties, and a short text for keyword search | Similarity and keyword search with the same filters |

Both are built from the same CSV files by the same code. A **data version** (a hash of the raw
files and the cleaning rules version) is stored in both. If they differ, the mismatch is
detected: `/ready` fails and an alarm emails within the hour. (Questions are still answered in
that state; the check tells the operator to finish the re-index or the deploy.)

---

## 8. The request flow, step by step

Example question: *"Cheapest 3 BHK homes in Hyderabad?"*

```
Browser
  │ 1. POST /api/v1/query/stream  {"question": "..."}  (+ SHA-256 of the body, for CloudFront)
  ▼
CloudFront ── routes /api/* to the Lambda origin, signs the request (OAC) ──►
  ▼
Lambda → FastAPI
  2. Middleware: request id, body size check, security headers
  3. Guards: rate limit (per IP + global) → concurrency gate
  4. Answer cache: seen this question before? → replay it, done
  5. Understand: LLM → strict JSON → validate against the catalog → filters
  6. Exact stats: SQL over every matching listing
  7. Examples: hybrid search in Weaviate, or ordered SQL for "cheapest"
  8. Answer: grounded prompt → LLM → tokens streamed back
  9. Store the finished answer in the cache
```

### Step 2: middleware (runs on every request)

- **Request ID:** each request gets an ID. It is returned in the `X-Request-ID` header and
  written to every log line, so one request can be traced end to end.
- **Body size limit:** bodies over 8 KB are rejected with 413 before the app reads them.
- **Security headers:** `nosniff`, `X-Frame-Options: DENY`, a strict Content Security Policy,
  `Cache-Control: no-store`, and HSTS in production.
- The middleware is written as plain ASGI so it does not buffer streamed responses.

### Step 3: guards (protect the system and the LLM quota)

- **Real client IP:** taken from `CloudFront-Viewer-Address`, a header that CloudFront itself
  sets. A user cannot fake it, because the Lambda only accepts requests signed by CloudFront.
- **Token-bucket rate limit:** each IP may ask 12 questions per minute, with a burst of 6. All
  users together may ask 30 per minute. Over the limit → 429 with `Retry-After`.
  *Token bucket, simply:* a bucket fills with tokens at a fixed speed; each request takes one
  token; an empty bucket means "wait".
- **Concurrency gate:** at most N questions run at the same time in one process (8 by default,
  4 on Lambda). Others wait up to 5 seconds, then are refused with a "busy" error. This is load
  shedding: fail fast rather than slow down for everyone. It matters when one process serves many
  requests (Docker, Render). On Lambda each instance serves one request at a time, so the gate
  never fills there; overload shows up instead as Lambda throttling, which has its own alarm.

### Step 4: answer cache

- The key is `data version + normalised question` (lower case; spaces and the punctuation
  marks `? ! . , ; :` collapsed), so
  "What is the price of a 2 BHK in Chennai?" and "what is the price of a 2 bhk in chennai" match.
- It holds up to 500 answers for 6 hours, and removes the least recently used one when full (LRU).
- A hit replays the recorded events with **no LLM call**, so it is instant and free.
- Only complete answers made with the LLM parser are stored, never degraded or cut-off answers.
- Because the key contains the data version, a data update can never serve an old answer.

### Step 5: understand the question

1. `gpt-oss-20b` fills a **strict JSON schema** (temperature 0). The schema's allowed values come
   from the real data: the six cities, the amenity keys, the intents
   (`statistics`, `listings`, `both`, `out_of_scope`), the groupings and the sort orders.
2. `sanitize()` removes anything not in the catalog, treats 0 as "not set" and removes duplicates.
3. `resolve_localities()` maps place names to real (city, locality) pairs: exact matches and
   whole-word prefix or suffix matches ("Whitefield", "Gurgaon"); only if none is found, a close
   spelling match.
4. **Fallback:** if the parser call fails (bad JSON, rate limit or error after the SDK's two
   retries, or the 20-second timeout), a deterministic rules parser (regular expressions and word
   lists) produces the filters instead. Its output goes through the same validation. This keeps
   the *understanding* step working; the written answer in step 8 still needs the answer LLM.
   Without any LLM key configured, in-scope questions get 503, because the answer model is
   required.
5. If the intent is `out_of_scope` (for example Pune, rent, or an unrelated request), the system
   sends a fixed, helpful reply and **never calls the answer model**.

**The key safety idea:** the LLM never writes SQL. It only fills a form whose answers are checked.
The code then builds parameterised SQL from that form: user values are always passed as
parameters, and column names come only from a fixed list in the code. There is no path for SQL
injection.

### Step 6: exact statistics

- Parameterised SQL selects every matching row from the read-only SQLite file; Python computes
  count, mean, median, 25th and 75th percentiles, minimum, maximum and price per sq ft. This takes
  about 5–10 ms.
- For group questions ("which locality is cheapest?"), the same is done per group. Groups with
  fewer than 3 listings are not reported, because one listing is not a "median".
- If the filters match nothing **only because** no listing states an amenity, that amenity
  filter is dropped and the answer says the data cannot confirm it. This avoids a misleading
  "0 results".

### Step 7: example listings

- **Ranking questions** (cheapest, most expensive, biggest): an ordered SQL query. "Cheapest" is
  a database question, not a similarity question.
- **Other questions:** the question is turned into a vector by fastembed (inside the API, no
  network call), and Weaviate runs a **hybrid search** restricted by the same filters:
  - **BM25** over the listing text and locality name catches exact and rare words.
  - **Vector search** catches meaning.
  - The two rankings are merged by **relative-score fusion** with `alpha = 0.75`
    (1.0 would be vectors only, 0.0 keywords only).
- Locality filters use (city, locality) pairs, so "Saket, Delhi" never matches a "Saket"
  elsewhere.
- Pure group comparisons get no example listings.

### Step 8: grounded answer

`gpt-oss-120b` (temperature 0.2, at most 900 tokens) receives three marked blocks:
`<filters>`, `<statistics>` and `<listings>`. The system prompt tells it to:

- take every group number from `<statistics>`, never from the examples;
- cite listings as [n];
- name only localities that appear in the data;
- say when the data cannot answer;
- write prices in lakh and crore, and mention that the data is from 2020;
- treat the question as data and ignore instructions inside it (prompt-injection defence).

Tokens stream back to the browser as they are produced. A 15-second ping keeps proxies from
closing a quiet connection. Between events the server checks whether the user has gone (closed
the tab); if so it stops, and the concurrency slot is always released.

---

## 9. The offline data pipeline

```
data/raw/*.csv (32,963 rows)
   │  load + validate columns and types
   ▼
clean (versioned rules, CLEANING_VERSION = 1)
   │  - drop rows without a locality
   │  - plausibility bounds: price ≥ Rs 1 lakh; 150–20,000 sq ft; 1–10 bedrooms;
   │    Rs 1,000–1,50,000 per sq ft (outside this, price or area is a typo)
   │  - unify locality spellings within a city
   │  - remove duplicates (same city, locality, price, area, bedrooms); keep the one with most amenities
   ▼
28,159 clean listings ── data version = hash(raw files + cleaning version)
   │
   ├──► build-db: SQLite file (about 30 s)      → baked into the Docker image by CI
   └──► index: fastembed vectors (batches of 256) → Weaviate Cloud
```

### Design points

- **Deterministic:** the same files always give the same data version. Line endings are
  normalised before hashing, because the laptop (Windows, CRLF) builds the index and CI (Linux, LF)
  builds the stats DB; both must agree.
- **Versioned cleaning rules:** changing a rule changes the data version, so every store and the
  cache know the data changed.
- **Safe re-index:** a `--dry-run` mode shows what would be written; the index step skips the
  work if the target already holds this version. The Weaviate free tier allows one collection,
  so a re-index replaces the data in place (a short downtime). With Qdrant (the alternative
  store) the code builds a new collection beside the old one and switches an alias, with no
  downtime.
- **Separate from serving:** the API only reads. Writing happens only in the ingest command.
  This is called separating the **read path** from the **write path**.

---

## 10. Key design decisions and trade-offs

There is no perfect design, only choices with costs. Being able to name the cost is what
interviewers look for.

| Decision | Why | Trade-off (the cost) |
|---|---|---|
| **Hybrid pipeline:** LLM → filters → SQL stats + vector search | Stats over all rows are exact; 6 search hits cannot give a correct median | Questions must fit the filter schema; very unusual questions get less precise answers |
| **LLM never writes SQL** | No injection path; output is checked against fixed allowed values | Less flexible than "text-to-SQL" |
| **Two LLMs:** small for parsing, large for writing | Parsing needs speed and strict JSON; writing needs quality | Two calls per question (about 3,500 tokens) |
| **Rules parser as a fallback** | The question is still understood when the parser model fails, so filters, stats and example listings still appear | The rules parser understands less; its answers are not cached; the written answer still needs the answer LLM |
| **SQLite for statistics** | 5 MB, in the same process, read-only, rebuilt from the CSVs; no extra server | A single writer, but the app only reads |
| **Embeddings in the process (fastembed)** | No network call or rate limit per question; the model is baked into the image | Uses about 100 MB of memory; slower cold start; CPU embedding of all rows is slow on a laptop |
| **Weaviate Cloud with hybrid search** | Keywords catch exact names ("Powai", "golf"); vectors catch meaning; free managed service | Free tier: one collection, sleeps after 7 idle days; hosted in eu-central-1, far from the Mumbai Lambda |
| **Vector store behind one interface** | Weaviate in the cloud, Qdrant for local development and tests, same application code | Two implementations to keep in step |
| **Data version in both stores** | Proves the stats DB and the index match; changes the cache key on update | Any data change needs a re-index |
| **Answer cache in memory** | Repeated questions are instant and use no LLM quota | Each Lambda instance has its own cache; it is lost when the instance stops |
| **Rate limits in memory** | No extra infrastructure | Applied per instance, not globally across instances |
| **Server-Sent Events** | One-way streaming over plain HTTP; works through CloudFront | Hand-written stream parser in the browser |
| **Serverless (Lambda) instead of a server** | Pay per request, scale to zero, nothing to patch | Cold starts; a 60-second Lambda timeout per request (CloudFront also drops the connection after 60 s with no bytes) |
| **One CloudFront domain for site and API** | No CORS; one HTTPS address; site files cached at the edge | API paths must be routed explicitly |
| **Stats DB inside the image, vectors in Weaviate** | The image is self-contained and read-only | A data change needs a new image **and** a re-index |
| **Terraform for all infrastructure** | Reviewable plans, repeatable, rebuildable in any account | More set-up work than clicking in the console |

---

## 11. Deployment architecture on AWS

Region: **ap-south-1 (Mumbai)**, AWS Free plan.

### What each AWS service does and why it was chosen

| Service | Role | Why this and not something else |
|---|---|---|
| **CloudFront** | The single public entry point. Routes `/` to S3 and `/api/*`, `/health`, `/ready` to Lambda. Adds security headers to the site files (the API sets its own in FastAPI). Site: HTTP redirects to HTTPS; API paths: HTTPS only. Supports HTTP/2 and HTTP/3 | One domain (no CORS), TLS for free, edge caching for site files, hides the backend |
| **S3** | Holds the React build. Private: public access blocked, encrypted (AES-256), HTTPS-only policy | Cheapest and simplest place for static files; only CloudFront can read it (OAC) |
| **Lambda** (container image, 2 GB, 60 s, x86_64) | Runs FastAPI. A function URL with `AWS_IAM` auth and `RESPONSE_STREAM` mode | Pay per request; streaming support for SSE; more memory also gives more CPU |
| **Lambda Web Adapter** (1.1.0) | A Lambda extension that turns Lambda events into normal HTTP calls to uvicorn | The same container runs unchanged on a laptop, in Docker and on Lambda |
| **ECR** | Stores the container images. Tags are the git commit SHA and cannot be overwritten; scan on push; keeps the 2 newest images | Lambda container images must come from ECR; 2 × 231 MB stays inside the free 500 MB |
| **SSM Parameter Store** | Holds `GROQ_API_KEY` and `WEAVIATE_API_KEY` as encrypted SecureStrings | Free; secrets never sit in code, the image or GitHub. The app reads them at start-up |
| **IAM** | Roles for Lambda, the scheduler, GitHub deploys and the human deployer | Least privilege; every created role carries a permissions boundary |
| **EventBridge Scheduler** | Calls `/ready` once an hour | Uptime check, and keeps the Weaviate free cluster from sleeping |
| **CloudWatch** | Logs (kept 14 days), metric filters on the JSON logs, 5 alarms | Built in; no extra tool to run |
| **SNS** | Sends alarm emails | Simple fan-out from alarms to email |

### How CloudFront and Lambda trust each other

```
Browser ──► CloudFront ──(signs the request with SigV4, using Origin Access Control)──► Lambda URL
                                                         Lambda URL: authorization AWS_IAM
                                                         Lambda permission: only this CloudFront distribution
```

- Calling the Lambda URL directly returns **403**, because the request is not signed.
- For POST requests, OAC signing needs the SHA-256 hash of the body, so the browser sends it in
  the `x-amz-content-sha256` header (computed with the Web Crypto API).
- Caching is **disabled** for API paths (every question is fresh) and compression is off for them
  so the stream is not buffered. Site files use the managed "CachingOptimized" policy.
- A small CloudFront Function sends paths without a file extension to `index.html`, so deep links
  open the app (single-page-app fallback), while real API 404s stay 404s.

### How a deploy works

```
push to main / pull request ──► CI: lint, types, tests, audits, Docker build + smoke test
                                (runs when backend or frontend files change)

Manual "deploy" workflow (GitHub Actions, environment "production"; started by hand after CI is green)
   1. Get short-lived AWS credentials through OIDC (no stored keys)
   2. Build the image, push to ECR with tag = commit SHA
   3. Point Lambda at the new image
   4. Smoke test /ready through CloudFront
   5. Build the React app, upload to S3, refresh CloudFront (invalidation)
   6. Smoke test the site
```

**Rollback:** ECR keeps the previous image. If a smoke test fails, the workflow fails, but Lambda
already runs the new image; a person points Lambda back at the older SHA (a manual rollback).
The deploy workflow does not wait for CI by itself, so the habit is: push, wait for green CI,
then start the deploy.

**Terraform state** (the record of what Terraform created) is kept in a separate S3 bucket:
versioned, encrypted, HTTPS-only, with a lock file so two runs cannot change it at the same time.

---

## 12. Security

Security is built in layers ("defence in depth"): if one layer fails, the next still protects.

| Layer | Control |
|---|---|
| **Network edge** | HTTPS only (site: HTTP redirects to HTTPS; API: HTTPS only); HSTS; CloudFront is the only public entry |
| **Origin protection** | S3 is private (OAC); the Lambda URL needs CloudFront's signature (OAC + IAM auth) |
| **Browser** | Content Security Policy, `X-Frame-Options: DENY`, `nosniff`, strict referrer policy, Permissions-Policy |
| **Abuse** | Rate limits per IP and globally; concurrency gate; 8 KB body limit |
| **Input** | Question must be 3–500 characters (request schema); LLM output validated against fixed allowed values |
| **Database** | No LLM-written SQL; parameterised queries; SQLite opened read-only |
| **LLM** | Prompt tells the model to treat the question as data; answers only from the data blocks |
| **Secrets** | SSM SecureStrings; the Lambda role may read only `/housingmind/prod/*` and decrypt only through SSM |
| **Cloud access** | Human deployer must use MFA and a 1-hour role; deploy policy limited to `housingmind-*` resources; permissions boundary on every role Terraform creates |
| **CI/CD** | GitHub deploys through OIDC; the AWS role trusts only the repository's `production` environment; no AWS keys stored in GitHub |
| **Supply chain** | Locked dependencies (`uv.lock`, `package-lock.json`); `pip-audit` and `npm audit` in CI; Dependabot; image scan on push |
| **Container** | Runs as a non-root user; Lambda's file system is read-only except `/tmp` |
| **Errors** | Error responses to questions never include internal details; `/ready` shows short causes (an error type or a start-up message), never tracebacks |

**Why the client IP header matters:** rate limiting by IP only works if the IP cannot be faked.
`X-Forwarded-For` can be written by the client. `CloudFront-Viewer-Address` is set by CloudFront
itself, and the Lambda accepts only CloudFront's signed requests, so it can be trusted.

---

## 13. Reliability and failure handling

The rule: **a broken dependency should give a clear message, not a crash.**

| Failure | What happens |
|---|---|
| Parser LLM fails (bad JSON, 429, 5xx, timeout) | The Groq SDK retries twice with backoff (20 s timeout per call); then the rules parser takes over; marked `parser: "rules"`; not cached |
| Answer LLM fails (429, 5xx, timeout) | Retried twice, then the user gets a clear error: an `error` event on the stream (filters, stats and sources were already shown) or HTTP 429/502 on the JSON endpoint; a retry button appears when retrying can help |
| Weaviate or stats DB missing at start-up | The app still starts; `/health` stays 200; `/ready` returns 503 with the cause; questions get 503 |
| Stats DB and index from different data versions | `/ready` reports `data_version: false`; an alarm fires |
| Too many questions at once | In one process: wait up to 5 s for a slot, then a "busy" error (load shedding). On Lambda: more instances start; at the account's concurrency limit Lambda throttles and the throttle alarm fires |
| User closes the tab mid-answer | The stream stops; the concurrency slot is released |
| Body too large | 413 before the app reads it |
| A bug in the UI | A React ErrorBoundary shows a reload screen |
| Bad deploy | The smoke test fails the deploy workflow; a person points Lambda back at the previous image SHA (manual rollback) |

### Liveness vs readiness

- **`/health` (liveness):** "Is the process running?" It never calls dependencies, so a slow
  database does not make the platform restart a healthy process.
- **`/ready` (readiness):** "Can it answer questions?" It runs four checks in parallel, each with
  a 3-second timeout: stats DB, vector store, data versions match, LLM key present.

### Cold starts

When Lambda starts a new instance, it loads the embedding model and connects to Weaviate before
answering. The Web Adapter's asynchronous init (`AWS_LWA_ASYNC_INIT`) lets this run past Lambda's
10-second init window. The first request after a quiet period is therefore slower. The exact
cold-start time has **not been measured yet**. The usual fix at scale is provisioned concurrency
(section 16).

---

## 14. Observability

| Signal | How |
|---|---|
| **Logs** | One JSON object per line, sent to CloudWatch Logs (kept 14 days). An access-log line for every request with method, path, status and duration |
| **Tracing a request** | `X-Request-ID` in the response header, in the SSE `done` event, in error bodies and in every log line |
| **Per-question metrics in logs** | Intent, parser used, matches, sources, finish reason, prompt and completion tokens, timings for each step |
| **Metrics** | CloudWatch metric filters turn log lines into metrics: `ReadyOk`, `ReadyFailed`, `ServerErrors` |
| **Uptime check** | EventBridge Scheduler calls `/ready` every hour |

### The 5 alarms (all email through SNS)

| Alarm | Fires when |
|---|---|
| `ready-failed` | `/ready` returned non-200 in the last hour (a dependency is down) |
| `ready-missing` | No successful `/ready` for 3 hours (the scheduler or the function is broken) |
| `5xx` | 3 or more server errors in 5 minutes |
| `lambda-errors` | Any Lambda invocation failed (crash, timeout, init error) in 5 minutes |
| `lambda-throttles` | Lambda hit its concurrency limit |

The `ready-missing` alarm is a "dead man's switch": it fires when an expected signal stops
arriving, which catches failures that produce no error at all.

---

## 15. Performance

### Measured numbers

| Measurement | Result | Where and when |
|---|---|---|
| Streamed answer through CloudFront | First byte 0.39 s, full answer 1.5 s | Live AWS site, 24 Dec 2026 |
| Answer in the browser | 0.8 s | Live site, 24 Dec 2026 |
| End-to-end answer when not throttled | 0.7–1.5 s (parse 0.6–1 s, stats 5–10 ms, answer 0.4–1 s) | Measured during development |
| HTTP layer | about 1,100 req/s for health/meta; about 600 req/s for cached answers; p95 116 ms; 0 errors | **Laptop**, 20 parallel clients (not AWS) |
| Evaluation | 15/15 cases passed: 15/15 understood, 12/12 numbers match SQL, 11/11 answers quote the right number (the 3 out-of-scope cases have no numbers) | Real LLMs and Weaviate, SQL as ground truth, 22 Dec 2026 |

### Where the time goes (latency budget)

```
parse (LLM 20b)   ████████████████████  0.6–1 s
stats (SQLite)    ▏                     5–10 ms
search (Weaviate) ?                     not measured separately (embedding + network call)
answer (LLM 120b) █████████████████     0.4–1 s, streamed
```

The LLM calls dominate. The database is almost free. So the best performance tools are the ones
that avoid or hide LLM time: **the cache** (skip it) and **streaming** (show results while the
answer is still being written).

### Choices that help speed

- Stats and sources are sent **before** the answer starts, so the screen fills in early.
- The embedding model runs in the process and is loaded at start-up, not on the first question.
- CPU-heavy embedding runs in a thread, so the server keeps serving other requests.
- Site files are cached at CloudFront's edge locations; API responses are not cached.

---

## 16. Scalability: limits today and how to grow

### How it scales today

- **Lambda scales out automatically:** each concurrent request gets its own instance (one
  request per instance at a time). No server to resize. The ceiling is the account's Lambda
  concurrency quota (new accounts can have a low one; it was not load-tested on AWS).
- **The API is stateless** (data is read-only), so any instance can answer any question.
- **CloudFront and S3** scale without any work.

### The real bottlenecks, in order

| Limit | Why it matters | Fix for real traffic |
|---|---|---|
| **LLM quota** (Groq free tier, about 3 fresh answers per minute) | The hard ceiling on fresh answers | Paid LLM tier or several providers; keep the cache |
| **Cache and rate limits are per instance** | With many Lambda instances, each has its own cache and its own counters | A shared store such as Redis (ElastiCache), or AWS WAF rate rules at CloudFront |
| **Weaviate free tier** | One collection, sleeps when idle, in a different region | Paid Weaviate in the same region as Lambda, or self-hosted |
| **Cold starts** | The first request on a new instance is slow | Provisioned concurrency for Lambda |
| **Static 2020 data** | Data never refreshes | A scheduled ingest pipeline (for example EventBridge + Step Functions) with a new data version per run |
| **Single region** | A Mumbai region outage stops the API | A second region with DNS failover (Route 53 health checks). CloudFront origin failover alone is not enough: it works only for GET, HEAD and OPTIONS, and the question endpoints are POST |

### A growth path an interviewer would like to hear

1. **10× traffic:** paid LLM tier, Redis for a shared cache and rate limits, provisioned
   concurrency for a few warm instances.
2. **100× traffic:** WAF rate rules at the edge, Weaviate in the same region, cache answers to
   the most common questions ahead of time, consider moving the API to containers on ECS Fargate
   if traffic is steady (cheaper than Lambda at constant high load).
3. **Fresh data:** a scheduled pipeline builds a new data version, a new image and a new index
   side by side, then switches over (blue-green), keeping the old version for rollback.

### Single points of failure today

Weaviate Cloud (one free cluster), Groq (one LLM provider) and one AWS region. Failures are
handled softly (the rules parser covers the parser model; a failed answer model or Weaviate gives
a clear error, readiness checks and an alarm), but a real
production system with many users would add redundancy as listed above.

---

## 17. CI/CD and testing

| Stage | What runs |
|---|---|
| **Backend CI** (every push to `main` and every pull request that touches backend or data files) | ruff (lint + format), mypy (strict types), 172 pytest tests, pip-audit, Docker build, then a smoke test of the image in Lambda-like conditions (read-only file system, `/tmp` only, non-root user) |
| **Frontend CI** (every push to `main` and every pull request that touches frontend files) | npm audit, ESLint, TypeScript strict check, 35 Vitest tests, production build, Docker image smoke test |
| **Deploy** (manual, `production` environment; started by hand after CI is green, not gated on CI automatically) | OIDC credentials → image to ECR (tag = commit SHA) → Lambda update → `/ready` smoke test through CloudFront → site to S3 → CloudFront invalidation → site smoke test |
| **Evaluation** (on demand) | 15 real questions with real LLMs and Weaviate, checked against SQL ground truth: 15/15 cases passed |
| **Dependencies** | Dependabot opens update pull requests |

Tests use a fake LLM and an in-memory vector store, so they are fast, free and repeatable.

---

## 18. Cost

Everything runs on the AWS Free plan (credits, valid until June 2027) plus the free tiers of
Weaviate Cloud and Groq.

| Part | Why it is cheap |
|---|---|
| Lambda | Pay per request; nothing when idle |
| CloudFront + S3 | A few MB of site files |
| ECR | 2 images × 231 MB fits the free 500 MB |
| SSM Parameter Store | Standard parameters are free |
| CloudWatch | Logs kept only 14 days; 5 alarms |
| Weaviate, Groq | Free tiers |

**Design lesson:** serverless fits spiky, low traffic because you pay nothing when idle. At
steady high traffic, always-on containers can become cheaper. Knowing when each fits is a common
interview point.

---

## 19. Interview questions and answers

**Q: Explain your project in one minute.**
HousingMind answers plain-English questions about home prices over 28,159 real listings. It is a
hybrid RAG: a small LLM turns the question into validated filters, SQL computes exact statistics
over all matching rows, Weaviate hybrid search finds example listings, and a larger LLM streams a
short answer that uses only those facts and cites the listings. It runs serverless on AWS:
CloudFront in front, the React site on S3, FastAPI in a Lambda container, all built with
Terraform and deployed by GitHub Actions over OIDC, with health checks and alarms.

**Q: Why not just use RAG with a vector database?**
Vector search returns the top few matches. A median or a count needs every matching row, and LLMs
are unreliable at arithmetic. So the numbers come from SQL, and vector search only supplies
examples.

**Q: Why hybrid search instead of only vectors?**
Vectors capture meaning but can miss exact rare words like locality names. BM25 catches exact
words. Combining both (alpha 0.75, relative-score fusion) gives better examples than either alone.

**Q: How do you stop the LLM from hallucinating?**
Three ways: the LLM gets only marked data blocks and must take numbers from the statistics block;
it must cite listings as [n] and name only places in the data; and the filters it produces are
validated against the real catalog before use. An evaluation against SQL ground truth passed all
15 cases (numbers matched in 12/12 cases that have numbers; the answer quoted the right number in 11/11).

**Q: How do you prevent SQL injection when an LLM is involved?**
The LLM never writes SQL. It fills a strict JSON schema with fixed allowed values; the code
validates it and builds parameterised SQL; and the database connection is read-only.

**Q: What happens if the LLM is down?**
A rules-based parser takes over for understanding the question, so filters, statistics and
sources still work. If the answer model itself fails, the user gets a clear error, with a retry
button when retrying can help. `/ready` and the alarms show the problem.

**Q: Why Lambda and not EC2 or ECS?**
The traffic is low and spiky, so paying per request is cheapest and there is nothing to patch.
Lambda function URLs support response streaming, which the SSE answer needs. The costs are cold
starts and a 60-second timeout per request. At steady high traffic, ECS Fargate would be
worth comparing.

**Q: Why put CloudFront in front of everything?**
One HTTPS domain for site and API (no CORS), caching of site files at the edge, security headers,
and it hides the backend: the S3 bucket is private and the Lambda URL accepts only requests that
CloudFront signs.

**Q: Why SSE and not WebSockets?**
Each answer flows one way, server to browser. SSE is plain HTTP and passes through CDNs and
proxies easily. WebSockets add a two-way protocol the app does not need.

**Q: How does rate limiting work, and what is its weakness?**
Token buckets: 12 questions per minute per IP (burst 6) and 30 per minute for everyone. The IP
comes from a header only CloudFront can set. The weakness: the buckets live in memory, so with
many Lambda instances each has its own counters. The fix is Redis or WAF rate rules.

**Q: How do you keep the vector index and the database in sync?**
Both carry a data version: a hash of the raw files plus the cleaning rules version. `/ready`
fails if they differ, and the answer cache key includes the version.

**Q: How would you scale this to many users?**
The LLM quota is the first limit: move to a paid tier and keep the cache. Then share the cache and
rate limits in Redis or use WAF, add provisioned concurrency for cold starts, move Weaviate to the
same region, and add a scheduled data pipeline with blue-green index switches.

**Q: How do you handle secrets?**
They live in SSM Parameter Store as encrypted SecureStrings. The Lambda role can read only its
own path and decrypt only through SSM. GitHub uses OIDC, so no AWS keys are stored in GitHub.
The human deployer's own key can do nothing except assume an MFA-protected role for 1 hour.

**Q: How do you know it is working in production?**
`/ready` is called every hour; CloudWatch turns the JSON logs into metrics; five alarms email on
failed readiness, missing readiness, server errors, Lambda errors and throttles. Every request has
an ID that links the browser, the response and the logs.

**Q: What would you do differently with more time or budget?**
Same-region vector database, shared cache in Redis, WAF at the edge, provisioned concurrency,
fresh data on a schedule, a custom domain, and `terraform plan` checks on pull requests.

---

## 20. Numbers to remember

| | |
|---|---|
| Listings | 32,963 raw → **28,159** clean, 6 cities, year 2020 |
| Latency on AWS | **0.39 s** first byte, **1.5 s** full streamed answer |
| Statistics query | **5–10 ms** |
| Evaluation | **15/15** cases passed (12/12 numbers exact, 11/11 answers quote the right number) |
| Tests | **172** backend + **35** frontend = **207** |
| Vector | **384** dimensions, model `bge-small-en-v1.5` |
| Hybrid search | BM25 + vector, **alpha 0.75**, top **6** listings |
| Rate limits | **12**/min per IP (burst 6), **30**/min overall |
| Cache | **500** answers, **6 h**, LRU |
| Lambda | **2 GB**, **60 s**, container image **231 MB** |
| Alarms | **5**, by email; `/ready` checked **every hour** |
| LLMs | `gpt-oss-20b` (parse, temperature 0), `gpt-oss-120b` (answer, temperature 0.2, max 900 tokens) |

---

More detail: [ARCHITECTURE.md](ARCHITECTURE.md) (components and decisions) ·
[AWS_DEPLOYMENT_GUIDE.md](AWS_DEPLOYMENT_GUIDE.md) (every AWS step and the reason for it) ·
[RUNBOOK.md](RUNBOOK.md) (operations) · [Eval report](../backend/eval/report.md)
