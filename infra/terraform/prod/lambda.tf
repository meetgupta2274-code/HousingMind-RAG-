# ---------- execution role ----------

data "aws_iam_policy_document" "lambda_trust" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["lambda.amazonaws.com"]
    }
    condition {
      test     = "StringEquals"
      variable = "aws:SourceAccount"
      values   = [var.aws_account_id]
    }
  }
}

resource "aws_iam_role" "api" {
  name                 = "${local.api_name}-lambda"
  assume_role_policy   = data.aws_iam_policy_document.lambda_trust.json
  permissions_boundary = data.aws_iam_policy.boundary.arn
}

data "aws_iam_policy_document" "api" {
  statement {
    sid       = "WriteOwnLogs"
    actions   = ["logs:CreateLogStream", "logs:PutLogEvents"]
    resources = ["${aws_cloudwatch_log_group.api.arn}:*"]
  }

  # Secrets (GROQ_API_KEY, WEAVIATE_API_KEY) are SecureStrings under /housingmind/prod/,
  # encrypted with the AWS-managed aws/ssm key (its key policy already allows SSM to decrypt).
  statement {
    sid     = "ReadOwnSecrets"
    actions = ["ssm:GetParametersByPath", "ssm:GetParameter", "ssm:GetParameters"]
    resources = [
      "arn:aws:ssm:${var.region}:${var.aws_account_id}:parameter${trimsuffix(local.ssm_prefix, "/")}",
      "arn:aws:ssm:${var.region}:${var.aws_account_id}:parameter${local.ssm_prefix}*",
    ]
  }

  statement {
    sid       = "DecryptSecretsViaSsm"
    actions   = ["kms:Decrypt"]
    resources = ["arn:aws:kms:${var.region}:${var.aws_account_id}:key/*"]
    condition {
      test     = "StringEquals"
      variable = "kms:ViaService"
      values   = ["ssm.${var.region}.amazonaws.com"]
    }
  }
}

resource "aws_iam_role_policy" "api" {
  name   = "runtime"
  role   = aws_iam_role.api.id
  policy = data.aws_iam_policy_document.api.json
}

resource "aws_cloudwatch_log_group" "api" {
  name              = "/aws/lambda/${local.api_name}"
  retention_in_days = var.log_retention_days
}

# ---------- function ----------

resource "aws_lambda_function" "api" {
  function_name = local.api_name
  description   = "HousingMind RAG API (FastAPI behind the Lambda Web Adapter)"
  role          = aws_iam_role.api.arn
  package_type  = "Image"
  image_uri     = "${aws_ecr_repository.api.repository_url}:${var.api_image_tag}"
  architectures = ["x86_64"]
  memory_size   = var.lambda_memory_mb
  timeout       = var.lambda_timeout_s

  logging_config {
    log_format = "Text" # the app already writes one JSON object per line
    log_group  = aws_cloudwatch_log_group.api.name
  }

  environment {
    variables = {
      # app
      ENVIRONMENT            = "production"
      ENABLE_DOCS            = "false"
      LOG_JSON               = "true"
      VECTOR_STORE           = "weaviate"
      WEAVIATE_URL           = var.weaviate_url
      SSM_PARAMETER_PATH     = local.ssm_prefix
      CORS_ORIGINS           = "" # same origin behind CloudFront: no cross-origin callers
      CLIENT_IP_HEADER       = "CloudFront-Viewer-Address"
      TRUSTED_PROXY_HOPS     = "0"
      MAX_CONCURRENT_QUERIES = "4" # one Lambda instance serves one request at a time anyway
      # the file system is read-only except /tmp
      HOME           = "/tmp"
      XDG_CACHE_HOME = "/tmp/.cache"
      # Lambda Web Adapter
      AWS_LWA_PORT                 = "8000"
      AWS_LWA_INVOKE_MODE          = "response_stream"
      AWS_LWA_READINESS_CHECK_PATH = "/health"
      AWS_LWA_ASYNC_INIT           = "true" # model + Weaviate start can pass the 10 s init window
    }
  }

  lifecycle {
    # CI deploys new images (aws lambda update-function-code); Terraform owns the rest.
    ignore_changes = [image_uri]
  }

  depends_on = [aws_iam_role_policy.api, aws_ecr_repository_policy.api]
}

# Only CloudFront can call the URL: IAM auth + CloudFront origin access control signs requests.
resource "aws_lambda_function_url" "api" {
  function_name      = aws_lambda_function.api.function_name
  authorization_type = "AWS_IAM"
  invoke_mode        = "RESPONSE_STREAM"
}

resource "aws_lambda_permission" "cloudfront_url" {
  statement_id           = "AllowCloudFrontInvokeFunctionUrl"
  action                 = "lambda:InvokeFunctionUrl"
  function_name          = aws_lambda_function.api.function_name
  principal              = "cloudfront.amazonaws.com"
  source_arn             = aws_cloudfront_distribution.main.arn
  function_url_auth_type = "AWS_IAM"
}

# Function URLs created since late 2025 also need lambda:InvokeFunction for the caller.
resource "aws_lambda_permission" "cloudfront_invoke" {
  statement_id  = "AllowCloudFrontInvokeFunction"
  action        = "lambda:InvokeFunction"
  function_name = aws_lambda_function.api.function_name
  principal     = "cloudfront.amazonaws.com"
  source_arn    = aws_cloudfront_distribution.main.arn
}
