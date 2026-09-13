param(
    [switch]$ForceBuild,
    [switch]$BuildOnly,
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ForwardArgs = @()
)

$ErrorActionPreference = "Stop"
# dev.ps1 forwards an argument array; PowerShell does not bind switch names
# contained in that array as named parameters to another script.
$ForwardArgs = @($ForwardArgs | Where-Object {
    if ($_ -eq "-BuildOnly") { $script:BuildOnly = $true; $false }
    elseif ($_ -eq "-ForceBuild") { $script:ForceBuild = $true; $false }
    else { $true }
})
$desktopRoot = $PSScriptRoot
$repoRoot = (Resolve-Path (Join-Path $desktopRoot "..\..")).Path
$exe = Join-Path $desktopRoot "src-tauri\target\release\smartcampus-desktop.exe"

function Test-DesktopBuildNeeded {
    if ($ForceBuild -or -not (Test-Path $exe)) { return $true }
    $builtAt = (Get-Item $exe).LastWriteTimeUtc
    $sources = @(
        (Join-Path $desktopRoot "package.json"),
        (Join-Path $desktopRoot "pnpm-lock.yaml"),
        (Join-Path $desktopRoot "index.html"),
        (Join-Path $desktopRoot "vite.config.ts"),
        (Join-Path $desktopRoot "tsconfig.json")
    ) + @(
        Get-ChildItem (Join-Path $desktopRoot "src") -Recurse -File -ErrorAction SilentlyContinue |
            Select-Object -ExpandProperty FullName
    ) + @(
        Get-ChildItem (Join-Path $desktopRoot "src-tauri") -File -ErrorAction SilentlyContinue |
            Select-Object -ExpandProperty FullName
    ) + @(
        # Prune build output before recursion; filtering afterward still walks it all.
        Get-ChildItem (Join-Path $desktopRoot "src-tauri") -Directory -ErrorAction SilentlyContinue |
            Where-Object { $_.Name -ne "target" } |
            ForEach-Object { Get-ChildItem $_.FullName -Recurse -File -ErrorAction SilentlyContinue } |
            Select-Object -ExpandProperty FullName
    )
    return [bool]($sources | Where-Object { (Get-Item $_).LastWriteTimeUtc -gt $builtAt } | Select-Object -First 1)
}

if (Test-DesktopBuildNeeded) {
    if (-not (Get-Command pnpm -ErrorAction SilentlyContinue)) {
        throw "The SmartCampus desktop needs a build, but pnpm is not available on PATH."
    }
    Write-Host "Building SmartCampus desktop..."
    & pnpm --dir $desktopRoot install --frozen-lockfile
    if ($LASTEXITCODE -ne 0) { throw "Desktop dependency install failed." }
    & pnpm --dir $desktopRoot tauri build --no-bundle
    if ($LASTEXITCODE -ne 0) { throw "Desktop build failed." }
}

if (-not (Test-Path $exe)) {
    throw "SmartCampus desktop executable was not produced at $exe"
}

if ($BuildOnly) {
    Write-Host "SmartCampus desktop is built: $exe"
    exit 0
}

& $exe @ForwardArgs
exit $LASTEXITCODE
