# Bounded, restartable collection of old synthetic runs. Nothing is removed
# until collect.ps1 has copied and SHA-256 verified every protected source file.
param(
    [int]$MaxRuns = 3,
    [double]$MaxGiB = 2,
    [int]$KeepLatest = 3,
    [switch]$Apply
)
$ErrorActionPreference = 'Stop'
if ($MaxRuns -lt 1 -or $MaxGiB -le 0 -or $KeepLatest -lt 1) {
    throw 'MaxRuns, MaxGiB and KeepLatest must all be positive.'
}
$repoRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../..'))
$front = Join-Path $repoRoot 'dev.ps1'
# The front door prints tool output to the host, not the pipeline. Use the
# existing read-only supervised SSH helper to capture JSON without scraping UI.
. (Join-Path $repoRoot 'jetson/deploy/jetson_env.ps1')
$safeRoot = $JetsonDefaults.RemotePath.Replace("'", "'\''")
$command = "cd '$safeRoot' && .venv/bin/python -m jetson.benchmark retention --limit 1000 --keep-latest $KeepLatest"
$planText = Invoke-JetsonSshScript -ScriptText $command -CaptureOutput
$plan = $planText | ConvertFrom-Json
if ($plan.policy -ne 'verified-copy-only') { throw 'Unexpected retention policy; no copies started.' }
$budgetBytes = [long]($MaxGiB * 1GB)
$candidates = @()
$bytes = [long]0
foreach ($candidate in @($plan.candidates)) {
    if ($candidates.Count -ge $MaxRuns) { break }
    $estimate = [long]$candidate.recoverable_bytes
    if ($estimate -le 0 -or $estimate -gt ($budgetBytes - $bytes)) { continue }
    if ($candidate.name -notmatch '^[A-Za-z0-9][A-Za-z0-9._-]*$') { throw 'Unsafe run name in retention plan.' }
    $candidates += $candidate
    $bytes += $estimate
}
Write-Host ("Eligible runs: {0}; selected: {1}; estimated Jetson raw release: {2:N2} GiB" -f $plan.counts.archive_candidates, $candidates.Count, ($bytes / 1GB))
$candidates | Select-Object name, @{n='ReclaimGiB';e={[math]::Round($_.recoverable_bytes / 1GB, 2)}} | Format-Table | Out-Host
if (-not $Apply) {
    Write-Host 'Preview only. Add -Apply to copy and SHA-256 verify each selected run before releasing duplicate Jetson media.'
    return
}
$destinationDrive = (Get-Item $repoRoot).PSDrive
if ($destinationDrive.Free -lt ($bytes + 1GB)) {
    throw 'Laptop storage is too low for the selected copies and 1 GiB of safety space.'
}
foreach ($candidate in $candidates) {
    Write-Host "Collecting $($candidate.name) (verified copy required)..."
    & $front jetson benchmark collect $candidate.name
    if (-not $?) { throw "Collection failed: $($candidate.name). Stop without attempting other runs." }
}
Write-Host 'Selected collection operations completed. Original production recordings were not touched.'
