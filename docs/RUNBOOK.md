# Runbook

Everyday operations for HousingMind. Commands run from `backend/` unless stated.

**On AWS** (live at https://d2sq6rmak1bnhc.cloudfront.net): deploys, rollback, logs, alarms, key
rotation and teardown are in [AWS_DEPLOYMENT_GUIDE.md, section 6](AWS_DEPLOYMENT_GUIDE.md#6-everyday-operations).
AWS CLI and Terraform always run as the MFA role: `aws sts get-caller-identity --profile housingmind` first.

## Is it healthy?

| Check | Healthy | If not |
|---|---|---|
| `GET /health` | 200 `{"status":"ok"}` | The process is down: check the platform logs and restart |
| `GET /ready` | 200 `"status":"ready"` | See the table below; each check says what failed |

| `/ready` check | Meaning when it fails | Fix |
|---|---|---|
| `services` | Startup failed; `detail` has the cause (missing stats DB, vector store settings missing, …) | Fix the setting or file, then restart |
| `stats_db` | SQLite file missing or empty | Rebuild: `uv run python -m app.ingest build-db` (the Docker image builds it) |
| `vector_store` | Alias missing or collection empty | Run the index (below) |
| `data_version` | Stats DB and index come from different data versions | Re-run `index` with the current stats DB |
| `llm` | `GROQ_API_KEY` not set | Set the key; restart |

## Finding one request

Every response has an `X-Request-ID` header; the UI shows the first characters as "Ref:" on
errors. Search the logs for it. Every log line of that request carries the same `request_id`, and
the line `query answered` has the intent, matches, token counts and timings for each step. Question
text is never logged.

## Re-index (new data, changed cleaning rules, or a new embedding model)

The live index is never touched until a new one is complete and verified.

```powershell
uv run python -m app.ingest build-db               # 1. rebuild stats DB; prints counts and the new dataset_version
uv run python -m app.ingest index --dry-run        # 2. shows target collection, sample text, embeds 32 docs
uv run python -m app.ingest index --pilot 200      # 3. 200 docs into a separate "...__pilot" collection
uv run python -m app.ingest index                  # 4. full build, verify count, then switch the alias atomically
```

- Re-running with nothing changed is a no-op ("index already up to date"). Use `--force` to rebuild anyway.
- The previous collection is kept for rollback. Older ones and pilot collections are deleted on
  the next successful switch. Collections that don't start with `housing_listings__` (such as the
  old app's `housing_data`) are never touched.
- Deploy the new stats DB together with the new index. Until both are live, `/ready` reports a
  `data_version` mismatch.

**Weaviate (free tier, one collection):** the load replaces the `HousingListing` collection in
place, so questions fail for about 2 minutes while it runs. There is no rollback copy: keep the
stats DB and the source CSVs, and re-run the load to restore. To skip embedding, add
`--reuse-vectors path:../data/processed/qdrant_local` (or any Qdrant store holding the same version).

**Weaviate suspended after 7 idle days:** reactivate it in the Weaviate Cloud console (the data
is kept). On AWS the hourly scheduler calls `/ready`, which keeps it awake; the
`housingmind-ready-failed` alarm mails you if it is down anyway.

**On AWS** the stats DB is inside the Lambda image (built by CI from `data/raw`). After a data or
cleaning change: push, run the **deploy** workflow (`api`), then run the index above from the
laptop. `/ready` reports `data_version` failed between the two steps.

**Qdrant rollback:** point the alias back to the previous collection, for example in the Qdrant
dashboard (Collections → Aliases), or by running `update_collection_aliases` with the
`qdrant-client` package.

## Keys and secrets

- Secrets are only ever environment variables: `GROQ_API_KEY`, `WEAVIATE_API_KEY` (or `QDRANT_API_KEY`). They are never
  committed (`.env` is ignored) and never logged.
- On AWS they live in SSM Parameter Store (`/housingmind/prod/*`, SecureString) and are copied
  into the environment at startup (`SSM_PARAMETER_PATH`).
- To rotate: create the new key → set it on the platform (AWS: `infra/scripts/set-secrets.ps1`,
  then any Lambda configuration change to start fresh instances) → check `/ready` → revoke the old key.

## Accepted security risks

CI fails on any known vulnerability in shipped dependencies, except these documented ones.
Remove an exception from `.github/workflows/backend.yml` as soon as a fixed version exists
(Dependabot opens the update PR).

| Advisory | Package | Why it is accepted | Since |
|---|---|---|---|
| [GHSA-rr9w-vmjp-9cg9](https://github.com/advisories/GHSA-rr9w-vmjp-9cg9) (CVE-2026-137940) | Pillow 13.0.0 | Crash in `ImageMath` on a crafted TIFF. Pillow is only a dependency of fastembed (image models); HousingMind embeds text and never opens images, so the code path can't be reached. No fixed version released yet. | 22 Dec 2026 |

## Tuning

| Symptom | Setting |
|---|---|
| Many 429 "too many questions" for real users | Raise `RATE_LIMIT_PER_MINUTE` / `RATE_LIMIT_BURST` |
| Groq 429 or slow answers (free tier: ~8k tokens per minute per model) | Lower `GLOBAL_RATE_LIMIT_PER_MINUTE`; keep the answer cache on; move to a paid Groq tier |
| All users share one rate limit behind a proxy | Set `TRUSTED_PROXY_HOPS=1` (Render, API Gateway) or `CLIENT_IP_HEADER` (AWS: `CloudFront-Viewer-Address`, already set by Terraform) |
| 503 "busy answering other questions" | Raise `MAX_CONCURRENT_QUERIES` if memory allows |
| A model is retired by Groq | Change `LLM_PARSER_MODEL` / `LLM_ANSWER_MODEL`, then run the eval |

## Quality checks before a release

```powershell
uv run pytest; uv run ruff check app tests; uv run mypy
uv run python -m app.evaluation           # needs GROQ_API_KEY + a filled index; writes eval/report.md
cd ../frontend; npm test; npm run lint; npm run typecheck; npm run build
```

The eval uses about 30 LLM calls. With a free Groq key, run it at most a few times a day.
