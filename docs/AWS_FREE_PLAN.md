# AWS Free plan: research for deployment

Researched 22 Dec 2026 from AWS's own pages. The deployment will use the **Free plan**.

## The rules

| Question | Answer | Source |
|---|---|---|
| What you get | $100 credits at sign-up, plus up to $100 more by doing activities shown in the console's "Explore AWS" widget | [Free Tier FAQ](https://aws.amazon.com/free/faqs/) |
| How long it lasts | 6 months, or until the credits are used up, whichever comes first. It cannot be extended. | [FAQ](https://aws.amazon.com/free/faqs/), [Billing docs](https://docs.aws.amazon.com/awsaccountbilling/latest/aboutv2/free-tier-plans.md) |
| Can it charge money? | No. "No charges incur during usage." Usage beyond the always-free limits is paid from the credits. | [Billing docs](https://docs.aws.amazon.com/awsaccountbilling/latest/aboutv2/free-tier-plans.md) |
| Card needed to sign up? | "A payment method isn't required to sign up for most new customers." AWS may still ask for one to verify identity. | [FAQ](https://aws.amazon.com/free/faqs/) |
| What happens at the end | The account closes, and you lose access to resources and data. AWS keeps the data for **90 days**. Upgrading to Paid within those 90 days restores it; after that, everything is erased. | [FAQ](https://aws.amazon.com/free/faqs/), [Billing docs](https://docs.aws.amazon.com/awsaccountbilling/latest/aboutv2/free-tier-plans.md) |
| Upgrade later? | Yes, any time. Remaining credits carry over. You cannot go back from Paid to Free. | [FAQ](https://aws.amazon.com/free/faqs/) |
| Things that switch you to Paid automatically | Joining an AWS Organization, setting up a Control Tower landing zone, and a few contracts. **Avoid these.** | [Billing docs](https://docs.aws.amazon.com/awsaccountbilling/latest/aboutv2/free-tier-plans.md) |
| Alerts | Email when a service passes 85% of its free limit, plus periodic emails about the credit balance and end date | [Tracking docs](https://docs.aws.amazon.com/awsaccountbilling/latest/aboutv2/tracking-free-tier-usage.md) |

## Services available on the Free plan

Source: [Supported AWS services for Sign up for AWS (new)](https://docs.aws.amazon.com/accounts/latest/reference/supported-services-sign-up-new.html). Being on this list means the service is *available* on the Free plan, not that it's free of charge. Usage is paid from the credits unless an always-free allowance covers it.

| Service | On the Free plan? | Use for us |
|---|---|---|
| AWS Lambda | ✅ (Lambda@Edge not supported) | Backend |
| Amazon ECR | ✅ | Backend container image |
| Amazon API Gateway | ✅ | Optional, in front of Lambda |
| Amazon CloudFront | ✅ | Frontend CDN |
| Amazon S3 | ✅ | Frontend files |
| AWS Systems Manager, Secrets Manager | ✅ | Groq API key |
| Amazon CloudWatch / Logs | ✅ | Logs |
| AWS Budgets | ✅ | Cost alarm |
| Amazon EC2, ECS, Lightsail, Amplify | ✅ | Not needed |
| **Amazon S3 Vectors** | ❌ **not listed** | → can't be used on the Free plan |
| AWS App Runner | ❌ not listed | → not an option |

## Costs that matter for us

| Item | Allowance | Our use |
|---|---|---|
| Lambda | 1M requests and 400,000 GB-seconds per month, always free ([pricing](https://aws.amazon.com/lambda/pricing/)) | Far below the limit |
| ECR private storage | 500 MB per month for 12 months, then $0.10 per GB-month ([pricing](https://aws.amazon.com/ecr/pricing/)) | The image is about 0.7 to 1 GB, so a few cents a month from credits |
| CloudFront | $0 flat-rate "Free" plan: 1M requests and 100 GB a month ([pricing](https://aws.amazon.com/cloudfront/pricing/)) | Enough for the frontend. Not confirmed whether a Free-plan account can choose it; otherwise it's paid from credits |
| CloudWatch Logs | Paid separately from Lambda | Small; keep log retention short |

## Decisions that follow (updated 22 Dec 2026)

1. **Vector database: Weaviate Cloud free tier** (no card, managed, hybrid BM25 + vector search).
   S3 Vectors isn't on the Free plan, and Qdrant Cloud wants a card. The data (28,159 listings)
   is loaded and verified; the eval passes 15/15.
2. ~~Weaviate runs on AWS eu-central-1 (Frankfurt), so the backend goes in eu-central-1 too.~~
   **Changed 23 Dec 2026:** the new account's AWS-managed SCPs allow only its selected region,
   **ap-south-1 (Mumbai)**, so the backend runs there. Weaviate stays in Frankfurt: one search per
   question, about 120 ms, small next to the LLM time. CloudFront serves everything from edge
   locations near users. See [AWS_DEPLOYMENT_GUIDE.md](AWS_DEPLOYMENT_GUIDE.md#2-the-rules-this-account-lives-under).
3. **Lambda (container image from ECR) behind a function URL**, with response streaming for the
   live answer. The frontend goes on S3 + CloudFront.
4. **Keep Weaviate awake:** EventBridge Scheduler calls `/ready` every hour (built with Terraform),
   because free Weaviate databases are suspended after 7 idle days.
5. **Set a budget alarm on day one.** On the Free plan it can't charge, but it shows credit use.
6. **Plan for month 6:** upgrade to Paid (a few rupees a month), move the backend to another free
   host, or let it close. Export anything you need within the 90-day window.
