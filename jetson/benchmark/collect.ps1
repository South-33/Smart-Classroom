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
function Invoke-CollectionTransfer([string[]]$Paths) {
    $transfer = [System.Diagnostics.Process]::new()
    $transfer.StartInfo.FileName = "scp"
    $transfer.StartInfo.UseShellExecute = $false
    $transfer.StartInfo.CreateNoWindow = $true
    $transfer.StartInfo.Arguments = (@(
        "-q", "-r", "-i", $JetsonDefaults.KeyPath,
        "-o", "ConnectTimeout=7", "-o", "ServerAliveInterval=15",
        "-o", "ServerAliveCountMax=3", "-o", "StrictHostKeyChecking=accept-new"
    ) + $Paths | ForEach-Object { ConvertTo-WindowsProcessArgument $_ }) -join " "
    $elapsed = [Diagnostics.Stopwatch]::StartNew()
    $nextNotice = 15
    $started = $false
    try {
        $started = $transfer.Start()
        if (-not $started) { throw "Could not start collection transfer" }
        while (-not $transfer.WaitForExit(1000)) {
            if ($elapsed.Elapsed.TotalSeconds -ge $nextNotice) {
                $bytes = (Get-ChildItem -LiteralPath $staging -File -Recurse | Measure-Object Length -Sum).Sum
                $payloadNote = if ($null -ne $snapshot.total_bytes) { "{0:N1} MiB" -f ($snapshot.total_bytes / 1MB) } else { "unknown" }
                Write-Host ("Transfer staging (unverified): {0:N1} MiB after {1:N0}s; protected payload {2}. Hash verification follows." -f ($bytes / 1MB), $elapsed.Elapsed.TotalSeconds, $payloadNote)
                $nextNotice = $elapsed.Elapsed.TotalSeconds + 15
            }
        }
        return $transfer.ExitCode
    }
    finally {
        if ($started -and -not $transfer.HasExited) { $transfer.Kill($true) }
        $transfer.Dispose()
    }
}
$snapshot = Invoke-Collector "snapshot" | ConvertFrom-Json
$sizeNote = if ($null -ne $snapshot.total_bytes) { "; {0:N2} GiB" -f ($snapshot.total_bytes / 1GB) } else { "" }
Write-Host "Collection: $(@($snapshot.files.PSObject.Properties).Count) protected files$sizeNote. Existing staging is resumable; device evidence stays until hash verification."
foreach ($target in @($ownerRoot, $destination, $staging)) {
    if ((Test-Path -LiteralPath $target) -and ((Get-Item -LiteralPath $target).Attributes -band [IO.FileAttributes]::ReparsePoint)) {
        throw "Collection cannot use a linked output directory: $target"
    }
}
$destinationExists = Test-Path -LiteralPath $destination
$needsTransfer = -not $destinationExists
$stagedCopy = Join-Path $staging $runName
if ($destinationExists) {
    # A run directory can already exist locally because reports are copied or
    # generated before the large evidence payload is collected. Treat that as
    # a resumable partial copy, not proof that every device artifact is here.
    foreach ($entry in $snapshot.files.PSObject.Properties) {
        if ($snapshot.released -and $entry.Name -in @("summary.json", "brief.json", "report.html", "detail.html")) { continue }
        $localFile = [IO.Path]::GetFullPath((Join-Path $destination $entry.Name))
        if (-not $localFile.StartsWith($destination + [IO.Path]::DirectorySeparatorChar, [StringComparison]::OrdinalIgnoreCase)) { throw "Collection file is outside its run" }
        if (-not (Test-Path -LiteralPath $localFile -PathType Leaf)) {
            $needsTransfer = $true
            break
        }
    }
}

# A prior collection can fail after a complete transfer but before release.
# Reuse that staging copy when every protected source-evidence file is present;
# the hash pass below remains authoritative and will reject altered bytes.
if ($needsTransfer -and (Test-Path -LiteralPath $stagedCopy -PathType Container)) {
    $stagingComplete = $true
    foreach ($entry in $snapshot.files.PSObject.Properties) {
        $stagedFile = [IO.Path]::GetFullPath((Join-Path $stagedCopy $entry.Name))
        if (-not $stagedFile.StartsWith($stagedCopy + [IO.Path]::DirectorySeparatorChar, [StringComparison]::OrdinalIgnoreCase) -or
            -not (Test-Path -LiteralPath $stagedFile -PathType Leaf) -or
            (Get-FileHash -LiteralPath $stagedFile -Algorithm SHA256).Hash.ToLowerInvariant() -ne $entry.Value) {
            $stagingComplete = $false
            break
        }
    }
    if ($stagingComplete) {
        $copied = $stagedCopy
        $needsTransfer = $false
    }
}

if ($needsTransfer) {
    if ($snapshot.released) { throw "Device evidence was already collected, but this laptop copy is incomplete: $runName" }
    New-Item -ItemType Directory -Force -Path $staging | Out-Null
    $remote = "$($JetsonDefaults.RemotePath)/jetson/benchmark/output/$runName"
    $copied = Join-Path $staging $runName
    if (-not (Test-Path -LiteralPath $copied)) {
        # The first copy stays a single recursive transfer. If the connection
        # drops, scp leaves the completed files in staging and the next collect
        # resumes from the immutable device snapshot instead of deleting them.
        Write-Host "Copying saved evidence to laptop staging. This can take several minutes."
        $transferExit = Invoke-CollectionTransfer @("$($JetsonDefaults.User)@$($JetsonDefaults.HostName):$remote", "$staging/")
        if ($transferExit -ne 0) { throw "Collection transfer failed; verified staging is retained. Run the same command to resume. Device evidence is retained." }
    }
    else {
        $resumedFiles = 0
        $reusedFiles = 0
        foreach ($entry in $snapshot.files.PSObject.Properties) {
            $targetFile = [IO.Path]::GetFullPath((Join-Path $copied $entry.Name))
            if (-not $targetFile.StartsWith($copied + [IO.Path]::DirectorySeparatorChar, [StringComparison]::OrdinalIgnoreCase)) { throw "Collection file is outside its run" }
            if (
                (Test-Path -LiteralPath $targetFile -PathType Leaf) -and
                (Get-FileHash -LiteralPath $targetFile -Algorithm SHA256).Hash.ToLowerInvariant() -eq $entry.Value
            ) {
                $reusedFiles += 1
                continue
            }
            New-Item -ItemType Directory -Force -Path (Split-Path -Parent $targetFile) | Out-Null
            $temporary = "$targetFile.collecting-$PID"
            Remove-Item -LiteralPath $temporary -Force -ErrorAction SilentlyContinue
            $remoteFile = "$($JetsonDefaults.User)@$($JetsonDefaults.HostName):$remote/$($entry.Name)"
            $transferExit = Invoke-CollectionTransfer @($remoteFile, $temporary)
            if ($transferExit -ne 0) {
                Remove-Item -LiteralPath $temporary -Force -ErrorAction SilentlyContinue
                throw "Collection resume failed for $($entry.Name); verified staging is retained. Device evidence is retained."
            }
            if ((Get-FileHash -LiteralPath $temporary -Algorithm SHA256).Hash.ToLowerInvariant() -ne $entry.Value) {
                Remove-Item -LiteralPath $temporary -Force -ErrorAction SilentlyContinue
                throw "Collection resume hash mismatch: $($entry.Name). Device evidence is retained."
            }
            Move-Item -LiteralPath $temporary -Destination $targetFile -Force
            $resumedFiles += 1
        }
        Write-Host "Resumed collection: reused $reusedFiles verified files, copied $resumedFiles missing or incomplete files."
    }
}
else {
    if (-not $copied) { $copied = $destination }
}
Write-Host "Verifying $(@($snapshot.files.PSObject.Properties).Count) protected files before releasing device evidence."
foreach ($entry in $snapshot.files.PSObject.Properties) {
    # After release, these two reports can be rebuilt from the verified source
    # evidence. The initial copy still verifies every file before deletion.
    if ($snapshot.released -and $entry.Name -in @("summary.json", "brief.json", "report.html", "detail.html")) { continue }
    $file = [IO.Path]::GetFullPath((Join-Path $copied $entry.Name))
    if (-not $file.StartsWith($copied + [IO.Path]::DirectorySeparatorChar, [StringComparison]::OrdinalIgnoreCase)) { throw "Collection file is outside its run" }
    if ((Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash.ToLowerInvariant() -ne $entry.Value) { throw "Collection hash mismatch: $($entry.Name). Device evidence is retained." }
}
if ($copied -ne $destination) {
    if (-not $destinationExists) {
        # Both absolute paths were checked against the owner before this directory move.
        [IO.Directory]::Move($copied, $destination) # Fails if another destination appeared.
        [IO.Directory]::Delete($staging) # Remove only the empty transfer directory.
    }
    else {
        # Merge only files proven by the device snapshot. Existing local files
        # must already match exactly; never overwrite divergent evidence.
        foreach ($entry in $snapshot.files.PSObject.Properties) {
            $sourceFile = [IO.Path]::GetFullPath((Join-Path $copied $entry.Name))
            $targetFile = [IO.Path]::GetFullPath((Join-Path $destination $entry.Name))
            if (Test-Path -LiteralPath $targetFile -PathType Leaf) {
                if ((Get-FileHash -LiteralPath $targetFile -Algorithm SHA256).Hash.ToLowerInvariant() -ne $entry.Value) {
                    throw "Existing laptop evidence differs from the verified device file: $($entry.Name). Device evidence is retained."
                }
                continue
            }
            New-Item -ItemType Directory -Force -Path (Split-Path -Parent $targetFile) | Out-Null
            Copy-Item -LiteralPath $sourceFile -Destination $targetFile
        }
        Remove-Item -LiteralPath $staging -Recurse -Force
    }
}

# Compute summaries and HTML are deterministic views of the verified source
# evidence. Rebuild them locally after the hash pass so concurrent report
# generation on the Jetson cannot invalidate a long media transfer.
$resultPath = Join-Path $destination "result.json"
if (Test-Path -LiteralPath $resultPath -PathType Leaf) {
    $result = Get-Content -LiteralPath $resultPath -Raw | ConvertFrom-Json
    if ($result.scope -eq "full-device synthetic scene") {
        Write-Host "Rebuilding the compute report from verified laptop evidence."
        $python = Join-Path $repoRoot ".venv\Scripts\python.exe"
        if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
            throw "Project Python is required to rebuild collected benchmark reports: $python"
        }
        Push-Location $repoRoot
        try {
            & $python -m jetson.benchmark report $destination | Out-Null
            if ($LASTEXITCODE -ne 0) {
                throw "Could not rebuild collected benchmark reports; device evidence is retained."
            }
        }
        finally { Pop-Location }
    }
}
if ($snapshot.released) { Write-Host "Run already collected; laptop source evidence verified again: $destination"; return }
$released = Invoke-Collector "release" $snapshot.sha256
$released | Set-Content (Join-Path $destination "collection.json") -Encoding utf8
Write-Host "Collected and SHA-256 verified $(@($snapshot.files.PSObject.Properties).Count) files: $destination"
Write-Host "Device summaries remain. Use the verified laptop run to read the saved evidence."
