param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ForwardArgs = @()
)

$ErrorActionPreference = "Stop"
$repoRoot = Resolve-Path (Join-Path $PSScriptRoot "..\..")
. (Join-Path $repoRoot "jetson\deploy\jetson_env.ps1")

$dev = Join-Path $repoRoot "dev.ps1"
& $dev desktop --remote $JetsonDefaults.HostName @ForwardArgs
exit $LASTEXITCODE
