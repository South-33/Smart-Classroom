param(
    [string]$Url = $env:SMARTCAMPUS_REMOTE_URL,
    [string]$HostName,
    [int]$Port = 8765,
    [switch]$ForceBuild,
    [switch]$BuildOnly
)

$ErrorActionPreference = "Stop"
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..\..")).Path
. (Join-Path $repoRoot "jetson\deploy\jetson_env.ps1")

$shellRoot = Join-Path $repoRoot "ui\dashboard\desktop"
$manifest = Join-Path $shellRoot "Cargo.toml"
$exe = Join-Path $shellRoot "target\release\smartcampus-shell.exe"

function Test-ShellBuildRequired {
    if ($ForceBuild -or -not (Test-Path -LiteralPath $exe -PathType Leaf)) {
        return $true
    }

    $builtAt = (Get-Item -LiteralPath $exe).LastWriteTimeUtc
    $inputs = @(
        (Join-Path $shellRoot "Cargo.toml"),
        (Join-Path $shellRoot "Cargo.lock"),
        (Join-Path $shellRoot "build.rs"),
        (Join-Path $shellRoot "tauri.conf.json")
    )
    $inputs += Get-ChildItem -LiteralPath (Join-Path $shellRoot "src") -Recurse -File

    return @($inputs | Where-Object {
        $item = if ($_ -is [System.IO.FileInfo]) {
            $_
        }
        else {
            Get-Item -LiteralPath $_ -ErrorAction SilentlyContinue
        }
        $item -and $item.LastWriteTimeUtc -gt $builtAt
    }).Count -gt 0
}

if (Test-ShellBuildRequired) {
    if (-not (Get-Command cargo -ErrorAction SilentlyContinue)) {
        throw "Rust/Cargo is required once to build the SmartCampus desktop app."
    }
    Write-Host "Building SmartCampus desktop app..."
    & cargo build --release --locked --manifest-path $manifest
    if ($LASTEXITCODE -ne 0) {
        throw "SmartCampus desktop app build failed."
    }
}

if ($BuildOnly) {
    Write-Host "SmartCampus desktop app is ready: $exe"
    exit 0
}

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

Write-Host "Opening SmartCampus app: $targetUrl"
Start-Process -FilePath $exe -ArgumentList @("--url", $targetUrl)
