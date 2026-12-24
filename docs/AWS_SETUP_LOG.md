# AWS setup log (working notes for the final step-by-step guide)

Notes taken while setting up the AWS Free plan account for HousingMind.
No secrets, keys, account IDs or personal emails go in this file.

## Step 0 - Account sign-up (23 Dec 2026)

| Choice | What we picked | Why |
|---|---|---|
| Sign-up path | Normal "Continue with email" (not "advanced features") | The advanced path is for regulated / paid setups; the normal path offers the Free plan |
| Login method | Email (not Google/GitHub/Apple) | A separate root login fully under our control |
| Plan | **Free** (not Paid) | $100 credits (+ up to $100 more), 6 months, no charges; Paid can never go back to Free |
| Payment verification | UPI (Rs 2 check, autopay mandate up to Rs 15,000) | Identity check only; the Free plan does not charge. Mandate kept until the project ends, cancel later in the UPI app |
| Support | Basic (free) | Paid support plans cost money |
| Root user | MFA on, no access keys | Root can do everything; it must be locked down and never used for daily work |

Result: $100 credits, 183 days left (ends 22 Jun 2027).

## Step 1 - Budget alarm (23 Dec 2026)

Service: AWS Budgets (Billing and Cost Management -> Budgets -> Create budget).

| Setting | What we picked | Why |
|---|---|---|
| Setup type | Customize (advanced) | The simple templates hide the charge-type filter we need |
| Budget type | Cost budget | We care about money (USD), not usage hours or Savings Plans |
| Name | `housingmind-monthly-5usd` | Says the project, period and limit at a glance |
| Period | Monthly | AWS bills monthly; a monthly check catches a problem within weeks |
| Renewal | Recurring | Keeps working every month without re-creating it |
| Start month | Dec 2026 | Current month |
| Budgeting method | Fixed | Same limit every month; our usage is flat (no user growth) |
| Amount | $5.00 | Expected spend is under $1/month; $5 means "something is wrong" long before the $100 credits run out |
| Scope | All AWS services | Catch a cost from any service, including one we forgot about |
| Filter | Charge type **Excludes Credit, Refund** | Credits are negative line items that cancel the usage cost. Without this filter the budget always shows $0 and never alerts. Excluding them shows the real usage cost |
| Aggregate costs by | Unblended costs | The plain per-use price, easiest to read; nothing to amortize (no reservations) |
| Alert 1 | Actual > 20 % ($1) | Early warning: we expect under $1 |
| Alert 2 | Actual > 100 % ($5) | Limit reached |
| Alert 3 | Forecasted > 100 % ($5) | Warns early in the month if AWS predicts we will pass $5 |
| Email | Personal Gmail (verified) | Alerts must reach a mailbox we read |
| Actions | None | Actions stop EC2/apply IAM policies; we have nothing to stop and do not want automatic changes |

Notes:
- A budget does **not** stop spending, it only sends emails (AWS has no hard spend cap on budgets).
- The "Set up a cost budget" Explore AWS activity paid **$20** in credits -> $120 total.

## Step 2 - IAM deploy user + role (23 Dec 2026)

Files: `infra/aws/iam/` (policies + README with the access model).

| Choice | What we picked | Why |
|---|---|---|
| Identity type | IAM user + IAM role | IAM Identity Center needs AWS Organizations, which moves the account to the Paid plan |
| User | `meet-deployer`, console + 1 access key | Stops all daily use of root; console for viewing logs, key for the CLI |
| Group | `housingmind-deployers` with policy `HousingMindDeployerSelf` | Permissions on a group, not on the user (standard practice; easy to add/remove people) |
| User permissions | Manage own password/MFA/keys + assume one role; deny everything else without MFA | A leaked access key alone can do nothing |
| Role | `housingmind-deployer`, trust = only `meet-deployer` with MFA under 1 hour old, max session 1 h | Real work uses short-lived role credentials, never the long-lived key |
| Role permissions | Attached in the deploy step, scoped to `housingmind-*` in eu-central-1 | Least privilege: written once we know the exact resources |
| CLI | Named profiles `meet-deployer` + `housingmind`; never `default` | The laptop's `default` profile belongs to another (office) account |
| Key entry | Meet types the keys in `aws configure` himself | Keys never go in chat, git or any file other than `~/.aws/credentials` |

What actually happened (new simplified console, Dec 2026):
- **User groups are an "advanced feature"** on this account -> did NOT activate (unknown plan impact). The policy `HousingMindDeployerSelf` is attached **directly to the user** instead. Same protection.
- The user was created **without a console password** (AWS now says IAM users are for programmatic access only). Root + MFA is used for the rare console task.
- The console showed **no MFA option** for a user without a console password, so MFA was set up **from the CLI** by the user himself (the policy allows it without MFA):
  `aws iam create-virtual-mfa-device` (QR to `%TEMP%`, not the OneDrive Desktop) -> scan -> `aws iam enable-mfa-device` with 2 consecutive codes -> QR file deleted -> `aws iam list-mfa-devices` shows `meet-deployer-phone`.
- The MFA ARN is predictable (`arn:aws:iam::<account>:mfa/<device name>`); it is not a secret. The secret is the QR seed, which only the phone keeps.
- Downloaded key CSV deleted after `aws configure`.
- CLI profile `housingmind` (role + MFA) added to `%USERPROFILE%\.aws\config`; `default` (office account) untouched.

- Role `housingmind-deployer` created (no permissions yet), trust policy = only `meet-deployer` with MFA < 1 h.
- First test failed: `AccessDenied ... explicit deny in a service control policy` on `sts:AssumeRole`.

### Region finding (important)

Accounts from the new standard sign-up sit in an AWS-managed organization with fixed SCPs
(AWS docs: "SCPs and RCPs for projects", "project Regions"):

| Region | What is allowed |
|---|---|
| **Selected region = ap-south-1 (Mumbai)** | Everything on the Free plan list. Assigned from the contact-address country (India); cannot be changed without "advanced features" (Paid plan, irreversible) |
| us-east-1 | Only global services: IAM, STS, CloudFront, Route 53, CloudWatch Logs, KMS, WAF ... (no Lambda/ECR there) |
| us-west-2 | Almost nothing (Bedrock inference, CloudShell, support ...) |
| Any other region (eu-central-1 ...) | Denied (RegionFloor statement) |

Other SCP limits on this account: no IAM groups, no console passwords for IAM users, no account alias,
no Organizations / Identity Center, no Lambda@Edge, no multi-region features.

Decision: **everything regional runs in ap-south-1 (Mumbai)**: Lambda, ECR, S3, SSM, CloudWatch, Scheduler.
CloudFront stays global. Weaviate Cloud stays in eu-central-1 (one hybrid query per question,
about 120 ms Mumbai -> Frankfurt, small next to the 2-5 s LLM answer; no reload needed).

CLI profiles `meet-deployer` and `housingmind` switched to `ap-south-1`.
Test: `aws sts get-caller-identity --profile housingmind` -> `assumed-role/housingmind-deployer/meet-deploy` OK.

## Step 3 - Infrastructure as Code: Terraform (23 Dec 2026)

| Choice | What we picked | Why |
|---|---|---|
| IaC tool | **Terraform** 1.17 (winget), AWS provider ~> 6.0 (6.75) | Industry standard, multi-cloud skill; every resource reviewable in git |
| State | S3 bucket `housingmind-tfstate-<account>` (versioned, encrypted, TLS-only, private), **S3 native lock file** (`use_lockfile`) | No DynamoDB table needed any more; old state versions kept 90 days |
| State bucket creation | Separate `infra/terraform/bootstrap` stack with local state | Chicken-and-egg: the bucket must exist before the main stack can use it |
| Account guard | `allowed_account_ids` in both providers | The laptop's `default` profile is the office account: Terraform refuses any other account |
| Credentials for Terraform | `infra/scripts/tf.ps1`: checks the session is `housingmind-deployer`, passes the 1-hour role credentials for one run only | Terraform cannot ask for MFA codes; the AWS CLI does it once per hour |
| Secrets | `infra/scripts/set-secrets.ps1` -> SSM SecureString `/housingmind/prod/*`; app loads them at start (`app/core/ssm.py`) | Keys never in Terraform state, git, CLI arguments or Lambda env vars |
| Roles created by Terraform | Must carry the permissions boundary `housingmind-workload-boundary` | The deploy role can create roles, but never more powerful than the boundary (no privilege escalation) |
| Deploy role permissions | `HousingMindDeployPermissions`: only `housingmind-*` resources; denied from changing itself, its user, the boundary | Least privilege; a stolen session cannot widen its own access |
| CI/CD | GitHub Actions `deploy.yml` (manual), **OIDC** role `housingmind-github-deploy`, only from the `production` environment | No AWS keys stored in GitHub |

### Architecture (all in ap-south-1, CloudFront global)

- **CloudFront** (one HTTPS origin): `/` -> private **S3** bucket (OAC) with the React build; `/api/*`, `/health`, `/ready` -> **Lambda function URL** (IAM auth + OAC, response streaming). Security headers (CSP, HSTS) by a response headers policy; SPA fallback by a CloudFront Function.
- **Lambda** (container image from **ECR**, 2 GB, 60 s, x86_64) runs FastAPI through the **Lambda Web Adapter 1.1.0** extension. Read-only file system (HOME=/tmp).
- Browser computes the POST body SHA-256 (`x-amz-content-sha256`), required by CloudFront OAC for Lambda URLs.
- Real client IP for rate limiting from `CloudFront-Viewer-Address` (CloudFront sets it; cannot be faked).
- **EventBridge Scheduler** calls `/ready` every hour (uptime + keeps Weaviate free cluster awake).
- **CloudWatch**: log group (14 days), metric filters from the JSON access log, alarms (ready failed, ready missing 3 h, 5xx, Lambda errors, throttles) -> **SNS** email.
- ECR keeps the newest 2 images (changed from 3 on 24 Dec: 2 × 231 MB fits the free 500 MB).

### First-deploy order (chicken-and-egg: no Docker on the laptop, CI builds the image)

1. Root: create `housingmind-workload-boundary` + `HousingMindDeployPermissions`, attach the second to the role.
2. `tf.ps1 bootstrap init/apply` -> state bucket.
3. `set-secrets.ps1` -> SSM.
4. `tf.ps1 prod apply -target` ECR repo + GitHub OIDC role.
5. GitHub: environment `production` + variables; run `deploy` (api) -> first image pushed.
6. `tf.ps1 prod apply` with `api_image_tag=<sha>` -> Lambda, CloudFront, S3, monitoring.
7. Run `deploy` (all) -> web build uploaded, smoke tests.

## Step 4 - Deploy permissions + state bucket (23 Dec 2026)

- Root created `housingmind-workload-boundary` and `HousingMindDeployPermissions` (pasted from
  `infra/aws/iam/.rendered/`), attached the second to `housingmind-deployer`. Checked with
  `aws iam list-attached-role-policies --role-name housingmind-deployer --profile housingmind`.
- `tf.ps1 bootstrap plan` -> 7 to add -> reviewed -> `apply` with the saved plan file.
  Bucket `housingmind-tfstate-<account>`: public access block 4x true, versioning Enabled, AES256.
- Windows PowerShell traps found and fixed in `tf.ps1`: native stderr + `ErrorActionPreference=Stop`
  hid Terraform's errors; flags with a dot (`-out=x.tfplan`) must be quoted.

## Step 5 - Secrets, part 1, first image, part 2 (23-24 Dec 2026)

- `set-secrets.ps1`: `GROQ_API_KEY`, `WEAVIATE_API_KEY` -> SSM SecureString (aws/ssm key), values never printed.
- Part 1 (`-target`): ECR repo + policies, GitHub OIDC provider + `housingmind-github-deploy` role -> 6 added.
- GitHub environment `production` (only branch `main`) + variables; Render auto-deploy turned off
  (the old Render service built every push to `main` and failed).
- CI build failed once: a lost space in the Dockerfile `COPY --from=...:1.1.0 /lambda-adapter` line
  (found through the public check-run annotations API) -> fixed in `abc72ce`.
- `deploy` workflow (target `api`) pushed image `abc72ce...` (231 MB compressed) to ECR via OIDC.
- Part 2: 31 planned; 26 created, then two blockers:
  1. CloudFront rejects `x-amz-content-sha256` in an origin request policy (x-amz-* reserved; OAC
     signs with the viewer's hash anyway) -> removed from the list.
  2. **New-account block**: "Your account must be verified before you can add new CloudFront
     resources." -> AWS support case **179805150100732** (Account and billing -> Account Activation ->
     Account Verification, free on Basic support).
- Direct Lambda test (`aws lambda invoke` with the scheduler's `/ready` event): stats DB, Weaviate,
  SSM secrets, read-only file system all OK. `data_version` failed: the fingerprint hashed raw CSV
  bytes, Windows checkout = CRLF, Linux CI = LF -> fingerprint now normalises line endings
  (both give `324f07a100bd`); Weaviate must be re-indexed under that version.
- SNS alert email subscription confirmed.

- Weaviate re-indexed under `324f07a100bd` (full re-embed on the laptop, 8.5 min; the reuse-vectors
  guard correctly refused vectors labelled with the old version).
- Lambda `/ready` (direct invoke): `ready`, all 4 checks OK. Real question through the Lambda
  ("median price of a 2 BHK in Powai"): 200 in 3.8 s, LLM parser + stats (94 listings, median
  Rs 1.43 crore) + grounded answer.
- Trap: the MFA role session lasts 1 hour; after that the AWS CLI silently waits for a code in a
  non-interactive shell. Refresh with `aws sts get-caller-identity --profile housingmind` first.

## Step 6 - Go live (24 Dec 2026)

- AWS verified the account (case 179805150100732, reply after ~4 h). The `ready-missing` alarm
  had already cleared to OK by itself.
- Final plan: 4 to add (distribution, 2 Lambda permissions, web bucket policy), 0 change ->
  applied; CloudFront `E3AOI8H8L7VPXP` created in 3 min 15 s.
- Checks through CloudFront: `/health` + `/ready` 200; streamed question 200, first byte 0.39 s,
  total 1.5 s (filters, stats, sources, 246 tokens, done); POST without the body hash -> 403;
  direct function URL -> 403.
- GitHub variables `CLOUDFRONT_DISTRIBUTION_ID`, `SITE_URL` added; deploy #2 (`all`, `2aa19ea`):
  every step green (image, Lambda update, `/ready` smoke test, web build, S3 upload, invalidation,
  site smoke test).
- Browser: site "Online", suggested question answered in 0.8 s; no console errors; all security
  headers present; HTTP -> 301 HTTPS; deep links serve the app.
- **Live: https://d2sq6rmak1bnhc.cloudfront.net**

The clean, complete write-up of all steps is [AWS_DEPLOYMENT_GUIDE.md](AWS_DEPLOYMENT_GUIDE.md).
