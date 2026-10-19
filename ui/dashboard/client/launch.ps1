param(
    [string]$Url = $env:SMARTCAMPUS_REMOTE_URL,
    [string]$HostName,
    [int]$Port = 8765
)

$ErrorActionPreference = "Stop"
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..\..")).Path
. (Join-Path $repoRoot "jetson\deploy\jetson_env.ps1")

if ($Url) {
    try {
        $uri = [Uri]$Url
    }
    catch {
        throw "Invalid SmartCampus URL: $Url"
    }
    if (-not $uri.IsAbsoluteUri -or $uri.Scheme -notin @("http", "https")) {
        throw "SmartCampus URL must be an absolute http(s) URL."
    }
    $targetUrl = $uri.AbsoluteUri
}
else {
    $targetHost = if ($HostName) { $HostName } else { $JetsonDefaults.HostName }
    if (-not $targetHost) {
        throw "No Jetson host is configured."
    }
    $targetUrl = "http://${targetHost}:$Port/"
}

Write-Host "Opening SmartCampus: $targetUrl"
Start-Process $targetUrl
