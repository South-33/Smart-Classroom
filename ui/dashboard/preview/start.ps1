param([switch]$Shared)
$ErrorActionPreference = 'Stop'
Push-Location (Join-Path $PSScriptRoot '..')
$previousTarget = $env:SMARTCAMPUS_REMOTE_URL
try {
    if ($Shared) {
        $env:SMARTCAMPUS_REMOTE_URL = (Get-Content vercel.json -Raw | ConvertFrom-Json).redirects[0].destination
        $port = 1432
    } else {
        . ../../jetson/deploy/jetson_env.ps1
        $env:SMARTCAMPUS_REMOTE_URL = "http://$($JetsonDefaults.HostName):8765"
        $port = 1431
    }
    Write-Host "Preview at http://localhost:$port/preview/"
    pnpm exec vite --config preview/vite.config.mjs --host 127.0.0.1 --port $port --strictPort
} finally {
    $env:SMARTCAMPUS_REMOTE_URL = $previousTarget
    Pop-Location
}
