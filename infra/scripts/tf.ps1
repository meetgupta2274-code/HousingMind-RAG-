<#
.SYNOPSIS
  Run Terraform for HousingMind as the MFA-protected deploy role (never the default profile).

.DESCRIPTION
  1. Once per hour, refresh the MFA session in your own terminal (it asks for the code):
       aws sts get-caller-identity --profile housingmind
  2. Then, from the repository root:
       .\infra\scripts\tf.ps1 bootstrap init
       .\infra\scripts\tf.ps1 prod plan
  Quote Terraform flags that contain a dot, e.g. '-out=prod.tfplan' (Windows PowerShell
  would split them at the dot).
  The script checks that the session really is the housingmind-deployer role, hands its
  short-lived credentials to Terraform for this one run only, and removes them afterwards.
#>
param(
    [Parameter(Mandatory, Position = 0)]
    [ValidateSet('bootstrap', 'prod')]
    [string]$Stack,

    [Parameter(Position = 1, ValueFromRemainingArguments)]
    [string[]]$TerraformArgs
)

$ErrorActionPreference = 'Stop'
$AwsProfile = 'housingmind'
$Region = 'ap-south-1'

$terraform = (Get-Command terraform -ErrorAction SilentlyContinue).Source
if (-not $terraform) {
    $terraform = Get-ChildItem "$env:LOCALAPPDATA\Microsoft\WinGet\Packages" -Recurse -Filter terraform.exe -ErrorAction SilentlyContinue |
        Select-Object -First 1 -ExpandProperty FullName
}
if (-not $terraform) { throw 'terraform not found: winget install --id Hashicorp.Terraform -e' }

$identity = aws sts get-caller-identity --profile $AwsProfile --output json | ConvertFrom-Json
if ($LASTEXITCODE -ne 0 -or $identity.Arn -notmatch ':assumed-role/housingmind-deployer/') {
    throw "Not running as the housingmind-deployer role. Run: aws sts get-caller-identity --profile $AwsProfile"
}

$creds = aws configure export-credentials --profile $AwsProfile --format process | ConvertFrom-Json
if ($LASTEXITCODE -ne 0) { throw 'Could not read the role session; refresh it with the MFA code first.' }

$saved = @{}
foreach ($name in 'AWS_PROFILE', 'AWS_DEFAULT_PROFILE', 'AWS_ACCESS_KEY_ID', 'AWS_SECRET_ACCESS_KEY', 'AWS_SESSION_TOKEN', 'AWS_REGION', 'TF_VAR_aws_account_id') {
    $saved[$name] = [Environment]::GetEnvironmentVariable($name, 'Process')
}

try {
    Remove-Item Env:AWS_PROFILE, Env:AWS_DEFAULT_PROFILE -ErrorAction SilentlyContinue
    $env:AWS_ACCESS_KEY_ID = $creds.AccessKeyId
    $env:AWS_SECRET_ACCESS_KEY = $creds.SecretAccessKey
    $env:AWS_SESSION_TOKEN = $creds.SessionToken
    $env:AWS_REGION = $Region
    $env:TF_VAR_aws_account_id = $identity.Account

    $dir = Join-Path $PSScriptRoot "..\terraform\$Stack" | Resolve-Path
    $tfArgs = @($TerraformArgs | Where-Object { $_ })
    if ($Stack -eq 'prod' -and $tfArgs.Count -gt 0 -and $tfArgs[0] -eq 'init') {
        $tfArgs += "-backend-config=bucket=housingmind-tfstate-$($identity.Account)"
    }
    # Windows PowerShell 5.1 turns a native tool's stderr into an error record; with 'Stop'
    # that would abort on Terraform's first warning and hide the message. Use the exit code.
    $ErrorActionPreference = 'Continue'
    & $terraform "-chdir=$dir" @tfArgs
    $code = $LASTEXITCODE
}
finally {
    foreach ($name in $saved.Keys) {
        [Environment]::SetEnvironmentVariable($name, $saved[$name], 'Process')
    }
}
exit $code
