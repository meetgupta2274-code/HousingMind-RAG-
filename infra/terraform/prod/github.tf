# GitHub Actions deploys with short-lived credentials from OIDC; no AWS keys are stored in GitHub.
# Only workflow jobs that run in the repository's "production" environment can assume the role.

resource "aws_iam_openid_connect_provider" "github" {
  url            = "https://token.actions.githubusercontent.com"
  client_id_list = ["sts.amazonaws.com"]
}

data "aws_iam_policy_document" "github_trust" {
  statement {
    actions = ["sts:AssumeRoleWithWebIdentity"]
    principals {
      type        = "Federated"
      identifiers = [aws_iam_openid_connect_provider.github.arn]
    }
    condition {
      test     = "StringEquals"
      variable = "token.actions.githubusercontent.com:aud"
      values   = ["sts.amazonaws.com"]
    }
    condition {
      test     = "StringEquals"
      variable = "token.actions.githubusercontent.com:sub"
      values   = ["repo:${var.github_repository}:environment:production"]
    }
  }
}

resource "aws_iam_role" "github_deploy" {
  name                 = "${local.name}-github-deploy"
  description          = "GitHub Actions: push the API image, update Lambda, upload the web build"
  assume_role_policy   = data.aws_iam_policy_document.github_trust.json
  permissions_boundary = data.aws_iam_policy.boundary.arn
  max_session_duration = 3600
}

# ARNs built from names (not resource references), so this role can be created before the
# Lambda function exists: the first image has to be pushed by CI before Lambda can use it.
locals {
  api_function_arn = "arn:aws:lambda:${var.region}:${var.aws_account_id}:function:${local.api_name}"
  web_bucket_arn   = "arn:aws:s3:::${local.name}-web-${var.aws_account_id}"
}

data "aws_iam_policy_document" "github_deploy" {
  statement {
    sid       = "EcrLogin"
    actions   = ["ecr:GetAuthorizationToken"]
    resources = ["*"]
  }

  statement {
    sid = "PushApiImage"
    actions = [
      "ecr:BatchCheckLayerAvailability",
      "ecr:BatchGetImage",
      "ecr:CompleteLayerUpload",
      "ecr:DescribeImages",
      "ecr:GetDownloadUrlForLayer",
      "ecr:InitiateLayerUpload",
      "ecr:PutImage",
      "ecr:UploadLayerPart",
    ]
    resources = [aws_ecr_repository.api.arn]
  }

  statement {
    sid = "DeployApi"
    actions = [
      "lambda:GetFunction",
      "lambda:GetFunctionConfiguration",
      "lambda:UpdateFunctionCode",
    ]
    resources = [local.api_function_arn]
  }

  statement {
    sid       = "ListWebBucket"
    actions   = ["s3:ListBucket"]
    resources = [local.web_bucket_arn]
  }

  statement {
    sid       = "UploadWebBuild"
    actions   = ["s3:PutObject", "s3:DeleteObject", "s3:GetObject"]
    resources = ["${local.web_bucket_arn}/*"]
  }

  statement {
    sid       = "RefreshCdn"
    actions   = ["cloudfront:CreateInvalidation", "cloudfront:GetInvalidation"]
    resources = ["arn:aws:cloudfront::${var.aws_account_id}:distribution/*"]
  }
}

resource "aws_iam_role_policy" "github_deploy" {
  name   = "deploy"
  role   = aws_iam_role.github_deploy.id
  policy = data.aws_iam_policy_document.github_deploy.json
}
