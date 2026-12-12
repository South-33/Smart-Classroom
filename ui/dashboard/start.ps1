param([switch]$Shared)
$ErrorActionPreference = 'Stop'
Push-Location -LiteralPath $PSScriptRoot
$previousTarget = $env:SMARTCAMPUS_REMOTE_URL
try {
    if ($Shared) {
        $env:SMARTCAMPUS_REMOTE_URL = (Get-Content vercel.json -Raw | ConvertFrom-Json).redirects[0].destination
        $port = 1432
        $mode = "shared"
    } else {
        . ../../jetson/deploy/jetson_env.ps1
        $env:SMARTCAMPUS_REMOTE_URL = "http://$($JetsonDefaults.HostName):8765"
        $port = 1431
        $mode = "development"
    }
    Write-Host "Dashboard at http://localhost:$port/"
    pnpm exec vite --mode $mode --host 127.0.0.1 --port $port --strictPort
} finally {
    $env:SMARTCAMPUS_REMOTE_URL = $previousTarget
    Pop-Location
}
