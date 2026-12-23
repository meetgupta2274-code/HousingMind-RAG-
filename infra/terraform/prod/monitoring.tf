# ---------- alerts go to one email ----------

resource "aws_sns_topic" "alerts" {
  name = "${local.name}-alerts"
}

resource "aws_sns_topic_subscription" "alerts_email" {
  topic_arn = aws_sns_topic.alerts.arn
  protocol  = "email"
  endpoint  = var.alert_email # AWS sends a confirmation mail; click it once
}

# ---------- hourly /ready ping (uptime check + keeps the Weaviate free cluster awake) ----------

data "aws_iam_policy_document" "scheduler_trust" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["scheduler.amazonaws.com"]
    }
    condition {
      test     = "StringEquals"
      variable = "aws:SourceAccount"
      values   = [var.aws_account_id]
    }
  }
}

resource "aws_iam_role" "scheduler" {
  name                 = "${local.name}-scheduler"
  assume_role_policy   = data.aws_iam_policy_document.scheduler_trust.json
  permissions_boundary = data.aws_iam_policy.boundary.arn
}

resource "aws_iam_role_policy" "scheduler" {
  name = "invoke-api"
  role = aws_iam_role.scheduler.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Sid      = "InvokeApi"
      Effect   = "Allow"
      Action   = "lambda:InvokeFunction"
      Resource = [aws_lambda_function.api.arn, "${aws_lambda_function.api.arn}:*"]
    }]
  })
}

resource "aws_scheduler_schedule" "ready_ping" {
  name                = "${local.name}-ready-ping"
  description         = "GET /ready through the Lambda Web Adapter"
  schedule_expression = var.ready_ping_schedule

  flexible_time_window {
    mode = "OFF"
  }

  target {
    arn      = aws_lambda_function.api.arn
    role_arn = aws_iam_role.scheduler.arn

    # A function-URL style HTTP event: the Web Adapter turns it into GET /ready on uvicorn.
    input = jsonencode({
      version         = "2.0"
      routeKey        = "$default"
      rawPath         = "/ready"
      rawQueryString  = ""
      headers         = { "user-agent" = "housingmind-scheduler", "host" = "scheduler.local" }
      isBase64Encoded = false
      requestContext = {
        accountId  = var.aws_account_id
        apiId      = "scheduler"
        domainName = "scheduler.local"
        requestId  = "scheduler-ready-ping"
        routeKey   = "$default"
        stage      = "$default"
        time       = "01/Jan/2026:00:00:00 +0000"
        timeEpoch  = 0
        http = {
          method    = "GET"
          path      = "/ready"
          protocol  = "HTTP/1.1"
          sourceIp  = "127.0.0.1"
          userAgent = "housingmind-scheduler"
        }
      }
    })

    retry_policy {
      maximum_retry_attempts       = 0 # the next ping comes in an hour anyway
      maximum_event_age_in_seconds = 300
    }
  }
}

# ---------- metrics from the app's JSON access log ----------

resource "aws_cloudwatch_log_metric_filter" "ready_ok" {
  name           = "${local.name}-ready-ok"
  log_group_name = aws_cloudwatch_log_group.api.name
  pattern        = "{ ($.path = \"/ready\") && ($.status = 200) }"
  metric_transformation {
    name      = "ReadyOk"
    namespace = "HousingMind"
    value     = "1"
    unit      = "Count"
  }
}

resource "aws_cloudwatch_log_metric_filter" "ready_failed" {
  name           = "${local.name}-ready-failed"
  log_group_name = aws_cloudwatch_log_group.api.name
  pattern        = "{ ($.path = \"/ready\") && ($.status != 200) }"
  metric_transformation {
    name      = "ReadyFailed"
    namespace = "HousingMind"
    value     = "1"
    unit      = "Count"
  }
}

resource "aws_cloudwatch_log_metric_filter" "server_errors" {
  name           = "${local.name}-5xx"
  log_group_name = aws_cloudwatch_log_group.api.name
  pattern        = "{ ($.msg = \"request\") && ($.status >= 500) }"
  metric_transformation {
    name      = "ServerErrors"
    namespace = "HousingMind"
    value     = "1"
    unit      = "Count"
  }
}

# ---------- alarms ----------

locals {
  alarm_actions = [aws_sns_topic.alerts.arn]
}

resource "aws_cloudwatch_metric_alarm" "ready_failed" {
  alarm_name          = "${local.name}-ready-failed"
  alarm_description   = "/ready returned non-200: a dependency (Weaviate, Groq key, stats DB) is down."
  namespace           = "HousingMind"
  metric_name         = "ReadyFailed"
  statistic           = "Sum"
  period              = 3600
  evaluation_periods  = 1
  threshold           = 1
  comparison_operator = "GreaterThanOrEqualToThreshold"
  treat_missing_data  = "notBreaching"
  alarm_actions       = local.alarm_actions
  ok_actions          = local.alarm_actions
}

resource "aws_cloudwatch_metric_alarm" "ready_missing" {
  alarm_name          = "${local.name}-ready-missing"
  alarm_description   = "No successful /ready ping for 3 hours: the scheduler or the function is broken."
  namespace           = "HousingMind"
  metric_name         = "ReadyOk"
  statistic           = "Sum"
  period              = 3600
  evaluation_periods  = 3
  threshold           = 1
  comparison_operator = "LessThanThreshold"
  treat_missing_data  = "breaching"
  alarm_actions       = local.alarm_actions
  ok_actions          = local.alarm_actions
}

resource "aws_cloudwatch_metric_alarm" "server_errors" {
  alarm_name          = "${local.name}-5xx"
  alarm_description   = "The API answered with 5xx."
  namespace           = "HousingMind"
  metric_name         = "ServerErrors"
  statistic           = "Sum"
  period              = 300
  evaluation_periods  = 1
  threshold           = 3
  comparison_operator = "GreaterThanOrEqualToThreshold"
  treat_missing_data  = "notBreaching"
  alarm_actions       = local.alarm_actions
}

resource "aws_cloudwatch_metric_alarm" "lambda_errors" {
  alarm_name          = "${local.name}-lambda-errors"
  alarm_description   = "Lambda invocations failed (crash, timeout, init error)."
  namespace           = "AWS/Lambda"
  metric_name         = "Errors"
  dimensions          = { FunctionName = aws_lambda_function.api.function_name }
  statistic           = "Sum"
  period              = 300
  evaluation_periods  = 1
  threshold           = 1
  comparison_operator = "GreaterThanOrEqualToThreshold"
  treat_missing_data  = "notBreaching"
  alarm_actions       = local.alarm_actions
}

resource "aws_cloudwatch_metric_alarm" "lambda_throttles" {
  alarm_name          = "${local.name}-lambda-throttles"
  alarm_description   = "Lambda hit its concurrency limit."
  namespace           = "AWS/Lambda"
  metric_name         = "Throttles"
  dimensions          = { FunctionName = aws_lambda_function.api.function_name }
  statistic           = "Sum"
  period              = 300
  evaluation_periods  = 1
  threshold           = 1
  comparison_operator = "GreaterThanOrEqualToThreshold"
  treat_missing_data  = "notBreaching"
  alarm_actions       = local.alarm_actions
}
