<#
.SYNOPSIS
  Copy the API keys from backend\.env into SSM Parameter Store (SecureString) for the Lambda.

.DESCRIPTION
  Values are read from the local .env file and sent through a temporary file that is deleted
  right after, so they never appear on a command line, in the console or in Terraform state.
  Only parameter names and versions are printed.

  First refresh the MFA session:  aws sts get-caller-identity --profile housingmind
  Then, from the repository root: .\infra\scripts\set-secrets.ps1
#>
param(
    [string]$EnvFile = (Join-Path $PSScriptRoot '..\..\backend\.env'),
    [string]$Prefix = '/housingmind/prod/',
    [string[]]$Names = @('GROQ_API_KEY', 'WEAVIATE_API_KEY')
)

$ErrorActionPreference = 'Stop'
$AwsProfile = 'housingmind'

$identity = aws sts get-caller-identity --profile $AwsProfile --output json | ConvertFrom-Json
if ($LASTEXITCODE -ne 0 -or $identity.Arn -notmatch ':assumed-role/housingmind-deployer/') {
    throw "Not running as the housingmind-deployer role. Run: aws sts get-caller-identity --profile $AwsProfile"
}

$values = @{}
foreach ($line in Get-Content -LiteralPath $EnvFile -Encoding utf8) {
    if ($line -match '^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*?)\s*$') {
        $values[$Matches[1].ToUpperInvariant()] = $Matches[2].Trim('"', "'")
    }
}

foreach ($name in $Names) {
    if (-not $values[$name]) { throw "$name is missing or empty in $EnvFile" }
    $tmp = New-TemporaryFile
    try {
        @{
            Name      = "$Prefix$name"
            Type      = 'SecureString'
            Value     = $values[$name]
            Overwrite = $true
            Tier      = 'Standard'
        } | ConvertTo-Json | Set-Content -LiteralPath $tmp -Encoding ascii -NoNewline
        $result = aws ssm put-parameter --profile $AwsProfile --cli-input-json "file://$tmp" --output json | ConvertFrom-Json
        if ($LASTEXITCODE -ne 0) { throw "put-parameter failed for $name" }
        Write-Output ("{0}{1}  version {2}" -f $Prefix, $name, $result.Version)
    }
    finally {
        Remove-Item -LiteralPath $tmp -Force -ErrorAction SilentlyContinue
    }
}
