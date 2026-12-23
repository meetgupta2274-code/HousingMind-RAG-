variable "aws_account_id" {
  description = "The personal AWS account. The provider refuses to run against any other account (the laptop's default profile is a different, office account)."
  type        = string

  validation {
    condition     = can(regex("^[0-9]{12}$", var.aws_account_id))
    error_message = "aws_account_id must be the 12-digit account id."
  }
}

variable "region" {
  description = "The account's selected region. Accounts from the standard sign-up can only use this region (plus global services)."
  type        = string
  default     = "ap-south-1"
}

variable "environment" {
  description = "Deployment name; part of resource names and the SSM path."
  type        = string
  default     = "prod"
}

variable "alert_email" {
  description = "Where CloudWatch alarms are sent (SNS email; confirm the subscription mail once)."
  type        = string
  sensitive   = true
}

variable "weaviate_url" {
  description = "Weaviate Cloud REST endpoint (not a secret; the API key lives in SSM)."
  type        = string
}

variable "github_repository" {
  description = "owner/name of the GitHub repository allowed to deploy via OIDC."
  type        = string
  default     = "meetgupta2274-code/HousingMind-RAG-"
}

variable "api_image_tag" {
  description = "Image tag used when the Lambda function is first created. Later deploys update the image from CI, and Terraform ignores the change."
  type        = string
}

variable "lambda_memory_mb" {
  description = "Lambda memory; CPU grows with it. 2 GB keeps embedding + cold start fast and stays far inside the free 400k GB-s per month."
  type        = number
  default     = 2048
}

variable "lambda_timeout_s" {
  description = "Longest request, incl. a streamed answer. CloudFront waits at most 60 s between bytes."
  type        = number
  default     = 60
}

variable "log_retention_days" {
  type    = number
  default = 14
}

variable "ready_ping_schedule" {
  description = "How often the scheduler calls /ready: an uptime check, and it keeps the Weaviate free cluster from idling out (7 days)."
  type        = string
  default     = "rate(1 hour)"
}
