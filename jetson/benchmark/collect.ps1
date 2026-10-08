param([Parameter(Mandatory=$true)][string]$Run)
$ErrorActionPreference = "Stop"
$repoRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot "../.."))
$ownerRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot "output"))
$runName = $Run.Replace("\", "/") -replace '^jetson/benchmark/output/', ''
if ($runName -notmatch '^[A-Za-z0-9][A-Za-z0-9._-]*$') { throw "Use one saved run name under jetson/benchmark/output" }
$destination = [IO.Path]::GetFullPath((Join-Path $ownerRoot $runName))
$staging = [IO.Path]::GetFullPath((Join-Path $ownerRoot ".collect-$runName"))
foreach ($target in @($destination, $staging)) {
    if ((Split-Path -Parent $target) -ne $ownerRoot) { throw "Collection path is outside its owner" }
}
. (Join-Path $repoRoot "jetson/deploy/jetson_env.ps1")
Assert-JetsonClientTools -NeedsScp
function Invoke-Collector([string]$Action, [string]$Digest = "") {
    # Run current owner code through the existing SSH transport. No sync or service restart.
    $collectorArgs = @($Action, $runName)
    if ($Digest) { $collectorArgs += $Digest }
    Invoke-CurrentRemotePython -Script "jetson/benchmark/collect.py" -Arguments $collectorArgs -CaptureOutput
}
$snapshot = Invoke-Collector "snapshot" | ConvertFrom-Json
foreach ($target in @($ownerRoot, $destination, $staging)) {
    if ((Test-Path -LiteralPath $target) -and ((Get-Item -LiteralPath $target).Attributes -band [IO.FileAttributes]::ReparsePoint)) {
        throw "Collection cannot use a linked output directory: $target"
    }
}
if (Test-Path -LiteralPath $destination) {
    $copied = $destination  # A prior copy may have finished before release was interrupted.
}
else {
    if ($snapshot.released) { throw "Device evidence was already collected. Use the laptop that holds the verified run: $runName" }
    New-Item -ItemType Directory -Force -Path $staging | Out-Null
    $remote = "$($JetsonDefaults.RemotePath)/jetson/benchmark/output/$runName"
    & scp -q -r -i $JetsonDefaults.KeyPath -o ConnectTimeout=7 -o StrictHostKeyChecking=accept-new "$($JetsonDefaults.User)@$($JetsonDefaults.HostName):$remote" "$staging/"
    if ($LASTEXITCODE -ne 0) { throw "Collection transfer failed; run the same command to resume. Device evidence is retained." }
    $copied = Join-Path $staging $runName
}
foreach ($entry in $snapshot.files.PSObject.Properties) {
    # After release, these two reports can be rebuilt from the verified source
    # evidence. The initial copy still verifies every file before deletion.
    if ($snapshot.released -and $entry.Name -in @("summary.json", "report.html")) { continue }
    $file = [IO.Path]::GetFullPath((Join-Path $copied $entry.Name))
    if (-not $file.StartsWith($copied + [IO.Path]::DirectorySeparatorChar, [StringComparison]::OrdinalIgnoreCase)) { throw "Collection file is outside its run" }
    if ((Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash.ToLowerInvariant() -ne $entry.Value) { throw "Collection hash mismatch: $($entry.Name). Device evidence is retained." }
}
if ($copied -ne $destination) {
    # Both absolute paths were checked against the owner before this directory move.
    [IO.Directory]::Move($copied, $destination) # Fails if another destination appeared.
    [IO.Directory]::Delete($staging) # Remove only the empty transfer directory.
}
if ($snapshot.released) { Write-Host "Run already collected; laptop source evidence verified again: $destination"; return }
$released = Invoke-Collector "release" $snapshot.sha256
$released | Set-Content (Join-Path $destination "collection.json") -Encoding utf8
Write-Host "Collected and SHA-256 verified $(@($snapshot.files.PSObject.Properties).Count) files: $destination"
Write-Host "Device summaries remain. Use the verified laptop run to read the saved evidence."
