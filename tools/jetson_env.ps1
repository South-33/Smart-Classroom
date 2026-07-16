param()

$repoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
$envFile = Join-Path $repoRoot ".codex\jetson.env"
$defaults = @{
    HostName = "jetson"
    User = $env:USERNAME
    KeyPath = "$env:USERPROFILE\.ssh\id_ed25519"
    RemotePath = "/home/$($env:USERNAME)/SmartCampus2"
}

if (Test-Path $envFile) {
    Get-Content $envFile | ForEach-Object {
        $line = $_.Trim()
        if (-not $line -or $line.StartsWith("#") -or -not $line.Contains("=")) {
            return
        }
        $parts = $line.Split("=", 2)
        $name = $parts[0].Trim()
        $value = $parts[1].Trim()
        switch ($name) {
            "JETSON_HOST" { $defaults.HostName = $value }
            "JETSON_USER" { $defaults.User = $value }
            "JETSON_SSH_KEY" { $defaults.KeyPath = $value }
            "JETSON_REMOTE_PATH" { $defaults.RemotePath = $value }
        }
    }
}

$processOverrides = @{
    HostName = $env:SMARTCAMPUS_JETSON_HOST
    User = $env:SMARTCAMPUS_JETSON_USER
    KeyPath = $env:SMARTCAMPUS_JETSON_SSH_KEY
    RemotePath = $env:SMARTCAMPUS_JETSON_REMOTE_PATH
}
foreach ($name in $processOverrides.Keys) {
    if ($processOverrides[$name]) {
        $defaults[$name] = $processOverrides[$name]
    }
}

$script:JetsonDefaults = [pscustomobject]$defaults

function Assert-JetsonClientTools {
    param(
        [string]$KeyPath = $JetsonDefaults.KeyPath,
        [switch]$NeedsScp,
        [switch]$NeedsTar
    )

    $required = @("ssh")
    if ($NeedsScp) { $required += "scp" }
    if ($NeedsTar) { $required += "tar" }
    foreach ($command in $required) {
        if (-not (Get-Command $command -ErrorAction SilentlyContinue)) {
            throw "Required command '$command' is not available on PATH."
        }
    }
    if (-not (Test-Path -LiteralPath $KeyPath -PathType Leaf)) {
        throw "Jetson SSH key not found: $KeyPath. Copy configs/jetson.env.example to .codex/jetson.env and set the local values."
    }
}

function Invoke-JetsonNative {
    param(
        [Parameter(Mandatory = $true)]
        [string]$Program,
        [Parameter(Mandatory = $true)]
        [string[]]$Arguments,
        [Parameter(Mandatory = $true)]
        [string]$FailureMessage
    )
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$FailureMessage (exit $LASTEXITCODE)"
    }
}
