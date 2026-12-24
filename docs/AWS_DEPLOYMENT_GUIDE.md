# HousingMind on AWS: the complete deployment guide

How HousingMind was deployed to AWS, step by step, with every decision and the reason for it.
It is written so that someone can repeat the whole deployment from an empty AWS account, and so
the owner can explain each choice in an interview.

- **Live site:** https://d2sq6rmak1bnhc.cloudfront.net
- **Deployed:** 23-24 December 2026, AWS **Free plan**, region **ap-south-1 (Mumbai)**
- **Cost:** paid from AWS credits only (well under $1 a month); the payment method is never charged
  on the Free plan
- Working notes with the exact order of events and every problem met: [AWS_SETUP_LOG.md](AWS_SETUP_LOG.md)
- Free plan research: [AWS_FREE_PLAN.md](AWS_FREE_PLAN.md) · access model: [infra/aws/iam/README.md](../infra/aws/iam/README.md)

---

## Contents

1. [Architecture](#1-architecture)
2. [The rules this account lives under](#2-the-rules-this-account-lives-under)
3. [Step by step](#3-step-by-step)
4. [Security model](#4-security-model)
5. [Monitoring](#5-monitoring)
6. [Everyday operations](#6-everyday-operations)
7. [Costs](#7-costs)
8. [Problems met and how they were solved](#8-problems-met-and-how-they-were-solved)
9. [Tearing it down](#9-tearing-it-down)
10. [What could come next](#10-what-could-come-next)

---

## 1. Architecture

```
 Browser
   │ HTTPS (HTTP/2 + HTTP/3, IPv6)
   ▼
 CloudFront  E3AOI8H8L7VPXP  ── security headers (CSP, HSTS, ...), SPA fallback function
   ├── /                 → S3 bucket housingmind-web-<account>   (private, read only by this CloudFront: OAC)
   └── /api/*, /health,  → Lambda function URL                    (IAM auth: only this CloudFront, OAC-signed)
       /ready               │ response streaming (Server-Sent Events)
                            ▼
                    Lambda housingmind-api  (container image from ECR, 2 GB, 60 s, x86_64)
                    FastAPI + uvicorn behind the AWS Lambda Web Adapter 1.1.0
                       ├── SQLite stats DB + embedding model: baked into the image (read-only)
                       ├── secrets: SSM Parameter Store /housingmind/prod/* (SecureString)
                       ├── Weaviate Cloud (eu-central-1): hybrid BM25 + vector search
                       └── Groq: gpt-oss-20b (question → filters), gpt-oss-120b (answer)

 EventBridge Scheduler ──(every hour)──► Lambda GET /ready   (uptime check + keeps Weaviate awake)
 CloudWatch Logs ── metric filters ── 5 alarms ──► SNS ──► email
 GitHub Actions ──(OIDC, no stored keys)──► ECR push, Lambda update, S3 upload, CloudFront refresh
 Terraform state ──► S3 bucket housingmind-tfstate-<account> (versioned, encrypted, lock file)
```

Measured after go-live (24 Dec 2026):

| Check | Result |
|---|---|
| Streamed question through CloudFront | first byte 0.39 s, full answer 1.5 s |
| Question in the browser ("median price of a 2 BHK in Chennai") | answered in 0.8 s, 2,176 listings, Rs 52 lakh |
| `/ready` through CloudFront | 200, all 4 checks OK |
| POST without the body hash | 403 (CloudFront signing enforced) |
| Calling the Lambda URL directly | 403 (only CloudFront may call it) |
| `http://` | 301 to `https://` |
| Browser console | no errors (CSP blocks nothing the app needs) |

## 2. The rules this account lives under

Accounts created through the new standard sign-up (2026) sit inside an AWS-managed organization
with fixed policies (SCPs). These shaped many decisions below.

| Rule | Effect on us |
|---|---|
| Only the **selected region** is fully usable. AWS picks it from the contact address (India → **ap-south-1**) | Everything regional runs in Mumbai. The first plan (Frankfurt, next to Weaviate) was impossible |
| us-east-1: global services only (IAM, STS, CloudFront, ...); us-west-2: almost nothing; all other regions denied | CloudFront still works (global). STS calls must go to ap-south-1, not Frankfurt |
| No IAM **user groups**, no **console passwords for IAM users**, no account alias | The deploy user is CLI-only; its policy is attached directly to the user |
| No Organizations, IAM Identity Center, Control Tower | No SSO; IAM user + role instead |
| "Activate advanced features" = Paid plan, **cannot be undone** | Never used |
| New accounts must be **verified** before creating CloudFront resources | One free support case (see step 3.11) |

## 3. Step by step

### 3.1 Create the account (Free plan)

| Choice | Picked | Why |
|---|---|---|
| Sign-up path | Normal "Continue with email" | The "advanced features" path is for regulated/paid setups |
| Login | Email (not Google/GitHub) | A separate root login fully under the owner's control |
| Plan | **Free** | $100 credits (+ up to $100 more for activities), 6 months, no charges. Paid can never go back to Free |
| Payment check | UPI (Rs 2, autopay mandate up to Rs 15,000) | Identity check only. Keep it until the project ends; cancel later in the UPI app |
| Support | Basic (free) | Account and billing cases are free |
| Root user | MFA on, **no access keys**, used only for the few console tasks below | Root can do everything; it must be locked down |

Result: $100 credits, 183 days. Creating the budget (next step) earned another $20.

### 3.2 Budget alarm (console, root)

Billing and Cost Management → Budgets → Create budget → **Customize (advanced)** → **Cost budget**.

| Setting | Value | Why |
|---|---|---|
| Name | `housingmind-monthly-5usd` | Project, period and limit at a glance |
| Period / renewal / method | Monthly, recurring, fixed | Flat usage, billed monthly |
| Amount | $5 | Expected spend is under $1; reaching $5 means something is wrong |
| Scope | All services | Catch a forgotten resource anywhere |
| **Filter** | Charge type **excludes Credit and Refund** | Credits are negative lines that cancel the cost. Without this filter the budget always shows $0 and never alerts |
| Alerts | Actual > 20 % ($1), actual > 100 %, forecast > 100 % → email | Early warning, limit, and "on the way to the limit" |
| Actions | none | Nothing to stop; no automatic changes |

A budget only sends emails; it never stops spending.

### 3.3 IAM: a deploy user that is useless without MFA

Policies are in [`infra/aws/iam/`](../infra/aws/iam/). Account-id-filled copies for pasting are written
to `infra/aws/iam/.rendered/` (git-ignored).

1. Policy `HousingMindDeployerSelf` ([deployer-group-policy.json](../infra/aws/iam/deployer-group-policy.json)):
   the user may manage its own MFA and keys, and **assume one role**. Everything else is denied
   unless MFA is present. Attached **directly** to the user (groups are blocked).
2. User `meet-deployer`: **no console password** (blocked anyway, and not needed), one access key.
3. Access key → `aws configure --profile meet-deployer` typed by the owner in his own terminal.
   The downloaded CSV was deleted afterwards.
4. MFA from the **CLI** (the simplified console shows no MFA option for programmatic users):
   ```powershell
   aws iam create-virtual-mfa-device --virtual-mfa-device-name meet-deployer-phone --bootstrap-method QRCodePNG --outfile "$env:TEMP\mfa-qr.png" --profile meet-deployer
   # scan the QR, then two consecutive codes:
   aws iam enable-mfa-device --user-name meet-deployer --serial-number arn:aws:iam::<account>:mfa/meet-deployer-phone --authentication-code1 <code1> --authentication-code2 <code2> --profile meet-deployer
   Remove-Item "$env:TEMP\mfa-qr.png"   # the QR holds the MFA secret
   ```
   The QR went to `%TEMP%`, not the Desktop, because the Desktop syncs to OneDrive.
5. Role `housingmind-deployer`, trust policy ([deployer-role-trust-policy.json](../infra/aws/iam/deployer-role-trust-policy.json)):
   only `meet-deployer`, only with **MFA less than 1 hour old**.
6. CLI profile `housingmind` in `%USERPROFILE%\.aws\config` (the laptop's `default` profile is a
   different, office account and is never used):
   ```ini
   [profile housingmind]
   role_arn = arn:aws:iam::<account>:role/housingmind-deployer
   source_profile = meet-deployer
   mfa_serial = arn:aws:iam::<account>:mfa/meet-deployer-phone
   role_session_name = meet-deploy
   duration_seconds = 3600
   region = ap-south-1
   ```
   `aws sts get-caller-identity --profile housingmind` asks for the code and prints
   `assumed-role/housingmind-deployer/meet-deploy`.
7. Two more policies, created once by root:
   - `housingmind-workload-boundary` ([workload-boundary-policy.json](../infra/aws/iam/workload-boundary-policy.json)):
     a **permissions boundary**, the most any project role may ever do (logs, read the project's
     secrets, invoke/update the project's Lambda, push to the project's ECR repo, write the web
     bucket, invalidate CloudFront).
   - `HousingMindDeployPermissions` ([deployer-role-permissions.json](../infra/aws/iam/deployer-role-permissions.json)),
     attached to the role: only `housingmind-*` resources in ap-south-1; may create IAM roles
     **only if they carry the boundary**; may pass roles only to Lambda and the scheduler; is
     **denied** any change to itself, its user, the boundary and these policies.

| Decision | Why |
|---|---|
| User + role, not just a user with permissions | The long-lived key alone can do nothing; real work uses 1-hour role credentials that need a phone code |
| Permissions boundary on every created role | The deploy role can create roles for Lambda/CI, but can never create one more powerful than the boundary: no privilege escalation |
| Self-protection deny | A stolen session cannot widen its own access |

### 3.4 Terraform

Terraform 1.17 (`winget install --id Hashicorp.Terraform -e`), AWS provider `~> 6.0` (6.75 at the
time). Code in [`infra/terraform/`](../infra/terraform/):

| Folder | What |
|---|---|
| `bootstrap/` | The state bucket only, with local state (it must exist before the main stack can use it) |
| `prod/` | Everything else; state in the bucket with S3's native lock file (`use_lockfile`, no DynamoDB) |

Both providers set `allowed_account_ids`: Terraform refuses to run against any other account.

Terraform cannot ask for MFA codes, so it runs through [`infra/scripts/tf.ps1`](../infra/scripts/tf.ps1):
it checks that the session really is `housingmind-deployer`, hands the 1-hour credentials to this
one Terraform run, and removes them afterwards.

```powershell
aws sts get-caller-identity --profile housingmind      # once per hour: MFA code
.\infra\scripts\tf.ps1 bootstrap init
.\infra\scripts\tf.ps1 bootstrap plan '-out=bootstrap.tfplan'
.\infra\scripts\tf.ps1 bootstrap apply 'bootstrap.tfplan'
```

Every apply in this project used a **saved plan file** that was reviewed first, so an apply does
exactly what was shown, nothing more.

### 3.5 Secrets into SSM

```powershell
.\infra\scripts\set-secrets.ps1
```

Reads `GROQ_API_KEY` and `WEAVIATE_API_KEY` from `backend/.env` and writes them as SSM
**SecureString** parameters under `/housingmind/prod/` (AWS-managed `aws/ssm` key). Values go
through a temporary file that is deleted at once: never on a command line, in the console output,
in Terraform state, in git, or in Lambda environment variables. Only names and versions are printed.

At startup the app copies them into its environment (`backend/app/core/ssm.py`, active only when
`SSM_PARAMETER_PATH` is set), so the rest of the code does not know about AWS.

### 3.6 App changes for Lambda

| Change | Why |
|---|---|
| Lambda Web Adapter 1.1.0 copied into the image (`/opt/extensions/lambda-adapter`) | Runs the unchanged FastAPI app on Lambda, including response streaming. Unused outside Lambda, so the same image still runs on Docker/Render |
| SSM secret loader | Secrets from Parameter Store, see 3.5 |
| `CLIENT_IP_HEADER=CloudFront-Viewer-Address` | Rate limits need the real client IP. CloudFront sets this header itself, so a visitor cannot fake it (counting `X-Forwarded-For` hops is fragile) |
| Frontend sends `x-amz-content-sha256` (SHA-256 of the POST body) when the API is on the same origin | CloudFront signs requests to the Lambda URL (OAC); AWS requires the body hash for POST and CloudFront cannot compute it |
| `HOME=/tmp`, `XDG_CACHE_HOME=/tmp/.cache` | Lambda's file system is read-only except `/tmp` |
| CI smoke test runs the image `--read-only --user 4321:4321` | Catches any hidden disk write or root-only file before it reaches Lambda |
| Dataset fingerprint ignores line endings | The laptop (Windows, CRLF) builds the vector index and CI (Linux, LF) builds the image; the same data must get the same version |

### 3.7 First deploy, part 1: ECR + GitHub OIDC

```powershell
.\infra\scripts\tf.ps1 prod init
.\infra\scripts\tf.ps1 prod plan '-out=part1.tfplan' '-target=aws_ecr_repository.api' '-target=aws_ecr_lifecycle_policy.api' '-target=aws_ecr_repository_policy.api' '-target=aws_iam_openid_connect_provider.github' '-target=aws_iam_role.github_deploy' '-target=aws_iam_role_policy.github_deploy'
.\infra\scripts\tf.ps1 prod apply 'part1.tfplan'
```

Why a targeted first apply: the laptop has no Docker, so **GitHub Actions builds the image**, and
Lambda can only be created once an image exists. Part 1 creates just what CI needs to push it.

| Resource | Settings and why |
|---|---|
| ECR `housingmind-api` | Immutable tags (a git sha always means the same image), scan on push, keep the newest 3 images, only `housingmind-*` Lambdas may pull |
| GitHub OIDC provider + role `housingmind-github-deploy` | CI gets 1-hour credentials from GitHub's identity token; **no AWS keys stored in GitHub**. Trusted only for `repo:<owner>/HousingMind-RAG-:environment:production`; carries the boundary |

### 3.8 GitHub environment and the first image

1. Repository → Settings → Environments → `production`; deployment branches: **only `main`**.
2. Environment variables (none are secrets): `AWS_DEPLOY_ROLE_ARN`, `AWS_REGION`, `ECR_REPOSITORY`,
   `LAMBDA_FUNCTION`, `WEB_BUCKET`, later `CLOUDFRONT_DISTRIBUTION_ID` and `SITE_URL` (from
   `terraform output`).
3. Actions → **deploy** → Run workflow → target `api`. It built the image and pushed it as
   `housingmind-api:<git sha>` (231 MB compressed). Images are built with `provenance: false`:
   Lambda needs a plain image manifest, not an attestation index.

### 3.9 First deploy, part 2: everything else

`api_image_tag = "<that sha>"` in `infra/terraform/prod/terraform.tfvars` (git-ignored, with the
alert email and the Weaviate URL), then a full plan and apply: Lambda + function URL, S3 web
bucket, CloudFront, origin access controls, header policies, SPA fallback function, log group,
metric filters, alarms, SNS, the hourly scheduler and its role.

Lambda settings and why:

| Setting | Value | Why |
|---|---|---|
| Package | Container image from ECR | The embedding model + stats DB make it too big for a zip; same image as Docker |
| Memory / timeout | 2 GB / 60 s | CPU grows with memory (fast embedding and cold start); 60 s = CloudFront's longest wait between bytes |
| Function URL | `AWS_IAM` auth, `RESPONSE_STREAMING` | Only CloudFront can call it; answers stream token by token |
| Image updates | `ignore_changes = [image_uri]` | CI deploys new images; Terraform owns everything else |
| `AWS_LWA_ASYNC_INIT=true` | | Loading the model + connecting Weaviate may pass Lambda's 10 s init window |

CloudFront settings and why:

| Setting | Why |
|---|---|
| One distribution, two origins | Site and API on **one origin**: no CORS at all, one HTTPS address |
| Origin access control (OAC) for S3 and for Lambda | The bucket stays private and the function URL only accepts CloudFront's signed requests |
| `/api/*`: caching disabled, compression off, custom origin request policy | Answers are per question; compression would buffer the stream; forward only `Accept`, `Content-Type`, `X-Request-ID`, `CloudFront-Viewer-Address` (never the viewer's Host) |
| Response headers policy on the site | CSP, HSTS, X-Frame-Options DENY, nosniff, Referrer-Policy, Permissions-Policy |
| CloudFront Function on the site | Deep links (paths without a file extension) get `index.html` |
| `PriceClass_200` | Includes India, skips the priciest edge regions |
| Default `*.cloudfront.net` certificate | No custom domain needed for this project |

### 3.10 Data: one version everywhere

`/ready` checks that the stats DB (in the image) and the Weaviate index come from the same
`dataset_version`. Re-index from the laptop when the data or the cleaning rules change:

```powershell
cd backend
uv run python -m app.ingest build-db
uv run python -m app.ingest index --dry-run
uv run python -m app.ingest index          # replaces the HousingListing collection (about 9 min with embedding)
```

Live version: `324f07a100bd`, 28,159 listings.

### 3.11 CloudFront account verification

New accounts get `AccessDenied: Your account must be verified before you can add new CloudFront
resources`. Fix: Support Center → describe the issue → **Create a case** → Account and billing →
Account Activation → Account Verification, with the error and its request id. Free on Basic
support. AWS verified the account in about 4 hours; then the last Terraform apply created
CloudFront (about 3 minutes).

### 3.12 Go live

1. Add `CLOUDFRONT_DISTRIBUTION_ID` and `SITE_URL` to the GitHub environment.
2. Actions → deploy → target `all`. The workflow:
   - builds and pushes the API image, points Lambda at it, waits until it is updated;
   - smoke-tests `/ready` **through CloudFront**;
   - builds the React app with `VITE_API_URL=""` (same origin);
   - uploads hashed assets (`max-age=1 year, immutable`), then the app shell (`no-cache`);
   - invalidates `/index.html` and `/`, waits, and smoke-tests the site.

## 4. Security model

| Layer | Protection |
|---|---|
| Account | Root with MFA and no keys; Free plan (cannot be charged); budget alarm; region locked by AWS |
| People | One CLI user; its key alone can do nothing; every action needs a role session with a fresh MFA code; sessions last 1 hour |
| CI | OIDC, no stored keys; only the `production` environment, only from `main`; role limited to push/update/upload/invalidate |
| Roles | Every Terraform-made role carries the permissions boundary; the deploy role cannot edit itself or the boundary |
| Network | HTTPS only (HTTP redirects); bucket private (OAC); Lambda URL accepts only CloudFront's signed requests; buckets deny non-TLS access |
| Secrets | SSM SecureString; never in git, state, logs, CLI arguments or Lambda environment |
| App | Rate limits by real client IP, global LLM quota guard, body size limit, strict input validation, security headers on API and site, no raw HTML rendering |
| Supply chain | pip-audit and npm audit in CI; ECR scan on push; Dependabot; pinned action versions; provider lock file with checksums |

## 5. Monitoring

| Alarm | Fires when | Usual cause |
|---|---|---|
| `housingmind-ready-failed` | an hourly `/ready` returned non-200 | Weaviate suspended or reloading, Groq key revoked, data versions differ |
| `housingmind-ready-missing` | no successful `/ready` for 3 hours | Scheduler or function broken |
| `housingmind-5xx` | 3+ server errors in 5 minutes | App or dependency failure |
| `housingmind-lambda-errors` | any failed invocation | Crash, timeout, init error |
| `housingmind-lambda-throttles` | any throttle | Concurrency limit reached |

All go to the SNS topic `housingmind-alerts` → email (confirmed once). "OK" mails follow when a
problem clears. Logs: CloudWatch `/aws/lambda/housingmind-api`, 14 days, one JSON object per line
with `request_id`, `path`, `status`, `duration_ms`.

## 6. Everyday operations

| Task | How |
|---|---|
| Deploy new code | Push to `main` (CI must be green) → Actions → deploy → `all` (or `api` / `web`) |
| Roll back the API | `aws lambda update-function-code --function-name housingmind-api --image-uri <ecr url>:<older sha> --profile housingmind` (ECR keeps the last 3 images) |
| Change infrastructure | Edit `infra/terraform/prod` → `tf.ps1 prod plan '-out=x.tfplan'` → review → `tf.ps1 prod apply 'x.tfplan'` |
| Rotate a key | New key in `backend/.env` → `set-secrets.ps1` → `aws lambda update-function-configuration --function-name housingmind-api --description "rotate <date>" --profile housingmind` (forces fresh instances) → check `/ready` → revoke the old key |
| Read logs | CloudWatch → Log groups → `/aws/lambda/housingmind-api`; search for the `X-Request-ID` the UI shows |
| Check health | `https://d2sq6rmak1bnhc.cloudfront.net/ready` |
| MFA session expired | `aws sts get-caller-identity --profile housingmind` (the CLI otherwise waits silently for a code in non-interactive shells) |

## 7. Costs

| Service | Usage | Cost |
|---|---|---|
| Lambda | a few thousand requests a month, 2 GB | free allowance (1M requests, 400k GB-s) |
| CloudFront | tiny traffic | free allowance |
| S3 (web + state) | a few MB | cents at most, from credits |
| ECR | 231 MB per image, up to 3 kept | ~$0.02 a month above the free 500 MB (keeping 2 images would fit) |
| SSM standard parameters, KMS `aws/ssm`, IAM, OIDC | | free |
| CloudWatch logs/alarms, EventBridge Scheduler, SNS email | low volume | free allowance |

Credits: $120. The account closes when the Free plan ends (6 months, 22 Jun 2027) or the credits
run out; AWS never charges the payment method on the Free plan unless the plan is upgraded.

## 8. Problems met and how they were solved

| Problem | Cause | Fix |
|---|---|---|
| IAM "Feature unavailable" for groups | Groups are blocked on standard-sign-up accounts | Policy attached directly to the user |
| No MFA option in the console for the IAM user | Simplified console hides it for users without a password | MFA set up from the CLI |
| `AssumeRole` denied by an SCP | The profile used eu-central-1; only the selected region (ap-south-1) is allowed | Region plan moved to Mumbai |
| Terraform errors hidden in PowerShell | Windows PowerShell 5.1 turns native stderr into an error and `Stop` aborts | `tf.ps1` uses the exit code instead |
| `Too many command line arguments` | PowerShell splits `-out=x.tfplan` at the dot | Quote such flags |
| Docker build failed in CI | A lost space in the adapter `COPY` line | Fixed; found through the public check-run annotations API |
| `x-amz-content-sha256` not allowed in the origin request policy | CloudFront reserves `x-amz-*` headers; OAC uses the viewer's hash anyway | Removed from the list |
| `Your account must be verified` for CloudFront | New-account safeguard | Free support case, verified in ~4 hours |
| `/ready` data_version mismatch on Lambda | Fingerprint hashed raw bytes: CRLF on Windows, LF on Linux | Fingerprint normalises line endings; Weaviate re-indexed |
| Old Render service failed on every push | It still auto-deployed `main` | Auto-deploy turned off |
| Commit message in PowerShell | `git commit -F -` does not read a here-string in PowerShell 5.1; UTF-8 files get a BOM | Write the message with `[IO.File]::WriteAllText` and use `-F <file>` |

## 9. Tearing it down

```powershell
aws sts get-caller-identity --profile housingmind
.\infra\scripts\tf.ps1 prod destroy            # review the list, then confirm
```

Terraform cannot delete an ECR repository that still holds images: delete them first
(`aws ecr batch-delete-image`, or the ECR console), or add `force_delete = true` to the repository.
Then delete the SSM parameters (`aws ssm delete-parameters --names /housingmind/prod/GROQ_API_KEY /housingmind/prod/WEAVIATE_API_KEY --profile housingmind`).
The state bucket has `prevent_destroy`: remove that line first if it should go too. The four
console-made IAM objects (user, role, boundary, deploy policy) and the budget are removed by root
in the console. Finally cancel the UPI autopay mandate in the UPI app.

## 10. What could come next

- ECR: keep 2 images instead of 3, to stay inside the free 500 MB.
- A custom domain (Route 53 + ACM certificate in us-east-1).
- AWS WAF rate rules at CloudFront (only with the CloudFront flat-rate plan; pay-as-you-go WAF costs money).
- Run `terraform plan` in CI on pull requests to show infrastructure changes before merge.
- Move the budget into Terraform (it was made in the console before Terraform existed).
