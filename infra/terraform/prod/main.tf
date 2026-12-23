# HousingMind production stack on the AWS Free plan.
#
#   browser -> CloudFront ->  /            -> S3 (React build, private, OAC)
#                          ->  /api/*, /health, /ready -> Lambda function URL (IAM auth, OAC,
#                                                          response streaming) -> FastAPI
#   Lambda -> Weaviate Cloud (vectors), Groq (LLM); secrets from SSM Parameter Store
#   Scheduler -> /ready every hour; CloudWatch alarms -> SNS email
#   GitHub Actions (OIDC, no stored keys) -> ECR image, Lambda update, S3 sync

provider "aws" {
  region              = var.region
  allowed_account_ids = [var.aws_account_id]

  default_tags {
    tags = {
      Project     = "housingmind"
      Environment = var.environment
      ManagedBy   = "terraform"
    }
  }
}

locals {
  name       = "housingmind"
  api_name   = "${local.name}-api"
  ssm_prefix = "/${local.name}/${var.environment}/"

  # Every IAM role this stack creates must carry this boundary. The deploy role can only
  # create roles with it, so it cannot hand out more than the boundary allows.
  # The boundary policy itself is created once by the account owner (infra/aws/iam/).
  boundary_arn = "arn:aws:iam::${var.aws_account_id}:policy/housingmind-workload-boundary"
}

data "aws_iam_policy" "boundary" {
  arn = local.boundary_arn
}
