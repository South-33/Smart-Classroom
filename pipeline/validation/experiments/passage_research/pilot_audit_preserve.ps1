<#
.SYNOPSIS
Preserve every newly completed independent validation audit without opening candidate output.

.DESCRIPTION
This is the catch-up front door for a recorder that can produce audits faster
than humans review them. It combines marker-only remote discovery with the
frozen-artifact preservation plan, fetches only the five pre-truth-safe files
for genuinely new completed sessions, then hash-binds the whole catch-up batch
as one preservation-only artifact.

Preservation is deliberately separate from the review/scoring queue. This
script never opens manifest.json, samples.jsonl, trigger metadata, tracks,
identities, or passage output. Existing conflicting local bytes fail closed.
#>
param(
    [string]$Media = "output/automatic_recordings",

    [Alias("frozen-dir")]
    [string]$FrozenDir = "pipeline/validation/experiments/passage_research/frozen",

    [string]$Output = "",

    [Alias("remote-recording-root")]
    [string]$RemoteRecordingRoot = "",

    [Alias("fragment-window-seconds")]
    [ValidateRange(1, 300)]
    [int]$FragmentWindowSeconds = 60,

    [Alias("plan-only")]
    [switch]$PlanOnly,

    [switch]$Screen
)

$ErrorActionPreference = "Stop"

$repoRoot = Resolve-Path (Join-Path $PSScriptRoot "..\..\..\..")
$transferScript = Join-Path $PSScriptRoot "pilot_recording_transfer.ps1"
$python = Join-Path $repoRoot ".venv\Scripts\python.exe"
$harnessModule = "pipeline.validation.experiments.passage_research.pilot_auto_passage_harness"

function Resolve-RepoPath {
    param([Parameter(Mandatory = $true)][string]$Path)
    if ([System.IO.Path]::IsPathRooted($Path)) {
        return [System.IO.Path]::GetFullPath($Path)
    }
    return [System.IO.Path]::GetFullPath((Join-Path $repoRoot $Path))
}

function Invoke-JsonNative {
    param(
        [Parameter(Mandatory = $true)][string]$Command,
        [Parameter(Mandatory = $true)][object[]]$Arguments,
        [Parameter(Mandatory = $true)][string]$FailureMessage
    )
    $lines = @(& $Command @Arguments)
    if ($LASTEXITCODE -ne 0) {
        throw "$FailureMessage (exit $LASTEXITCODE)"
    }
    $text = ($lines | ForEach-Object { [string]$_ }) -join "`n"
    if (-not $text.Trim()) {
        throw "$FailureMessage returned no JSON output."
    }
    try {
        return $text | ConvertFrom-Json
    }
    catch {
        throw "$FailureMessage returned invalid JSON: $($_.Exception.Message)"
    }
}

function Get-SessionStamp {
    param([Parameter(Mandatory = $true)][string]$SessionId)
    if ($SessionId -notmatch '^(\d{8})_(\d{6})_[A-Za-z0-9]+$') {
        throw "Cannot derive preservation artifact name from session ID: $SessionId"
    }
    return "$($Matches[1])_$($Matches[2])"
}

if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    throw "Python virtual environment is missing: $python"
}
if (-not (Test-Path -LiteralPath $transferScript -PathType Leaf)) {
    throw "Pilot recording transfer helper is missing: $transferScript"
}

$mediaRoot = Resolve-RepoPath $Media
$frozenRoot = Resolve-RepoPath $FrozenDir
if (-not (Test-Path -LiteralPath $frozenRoot -PathType Container)) {
    throw "Frozen artifact directory does not exist: $frozenRoot"
}
New-Item -ItemType Directory -Force -Path $mediaRoot | Out-Null

$preservationLock = $null
if (-not $PlanOnly) {
    $lockPath = Join-Path $repoRoot "output\passage_validation\audit_preservation.lock"
    New-Item -ItemType Directory -Force -Path (Split-Path $lockPath) | Out-Null
    try {
        $preservationLock = [System.IO.File]::Open(
            $lockPath,
            [System.IO.FileMode]::OpenOrCreate,
            [System.IO.FileAccess]::ReadWrite,
            [System.IO.FileShare]::None
        )
        $preservationLock.SetLength(0)
        $writer = [System.IO.StreamWriter]::new($preservationLock, [System.Text.Encoding]::UTF8, 1024, $true)
        try {
            $writer.WriteLine("pid=$PID")
            $writer.WriteLine("started_at=$([datetimeoffset]::Now.ToString('o'))")
            $writer.Flush()
            $preservationLock.Flush()
        }
        finally {
            $writer.Dispose()
        }
    }
    catch [System.IO.IOException] {
        throw "Another audit preservation transaction is already running. Wait for it to finish instead of starting a concurrent fetch. Lock: $lockPath"
    }
}

$tempRoot = Join-Path ([System.IO.Path]::GetTempPath()) "smartcampus-audit-preserve-$PID-$([guid]::NewGuid().ToString('N'))"
New-Item -ItemType Directory -Force -Path $tempRoot | Out-Null
try {
    $inboxArgs = @(
        "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $transferScript,
        "inbox", "-FragmentWindowSeconds", [string]$FragmentWindowSeconds
    )
    if ($RemoteRecordingRoot) {
        $inboxArgs += @("-RemoteRecordingRoot", $RemoteRecordingRoot)
    }
    $inbox = Invoke-JsonNative -Command "powershell" -Arguments $inboxArgs -FailureMessage "Audit inbox discovery failed"
    $inboxPath = Join-Path $tempRoot "inbox.json"
    $inbox | ConvertTo-Json -Depth 10 | Set-Content -LiteralPath $inboxPath -Encoding UTF8

    $plan = Invoke-JsonNative -Command $python -Arguments @(
        "-m", $harnessModule,
        "audit-preservation-plan",
        "--inbox", $inboxPath,
        "--frozen-dir", $frozenRoot
    ) -FailureMessage "Audit preservation planning failed"

    $newSessionIds = @($plan.new_session_ids | ForEach-Object { [string]$_ })
    $newAcquisitionFaultSessions = @($plan.new_acquisition_fault_sessions)
    $acquisitionFaultArtifact = $null

    # A completed scheduled audit can exist with valid zero-content audit
    # provenance but no usable A/B media. Preserve that fact from the same
    # candidate-blind inbox inventory instead of attempting an impossible scp
    # and wedging every later good audit behind it.
    if (-not $PlanOnly -and $newAcquisitionFaultSessions.Count) {
        $faultSessionIds = @(
            $newAcquisitionFaultSessions | ForEach-Object { [string]$_.session_id }
        )
        $faultFirstStamp = Get-SessionStamp $faultSessionIds[0]
        $faultLastStamp = Get-SessionStamp $faultSessionIds[-1]
        $faultOutputPath = Join-Path $frozenRoot "audit_missing_media_fault_${faultFirstStamp}_${faultLastStamp}_v1.json"
        if (Test-Path -LiteralPath $faultOutputPath) {
            throw "Refusing to rewrite existing frozen missing-media audit fault: $faultOutputPath"
        }
        $faultArgs = @(
            "-m", $harnessModule,
            "freeze-missing-audit-media-fault",
            "--inbox", $inboxPath,
            "--output", $faultOutputPath
        )
        foreach ($sessionId in $faultSessionIds) {
            $faultArgs += @("--session-id", $sessionId)
        }
        $fault = Invoke-JsonNative -Command $python -Arguments $faultArgs -FailureMessage "Missing-media audit fault freeze failed"
        $acquisitionFaultArtifact = [pscustomobject]@{
            path = [string]$fault.artifact
            sha256 = [string]$fault.sha256
            session_count = $faultSessionIds.Count
        }
    }

    if ($PlanOnly -or -not $newSessionIds.Count) {
        [pscustomobject]@{
            mode = "preserve-new-audits"
            plan_only = [bool]$PlanOnly
            changed = ($null -ne $acquisitionFaultArtifact)
            summary = $plan.summary
            new_session_ids = $newSessionIds
            new_acquisition_fault_sessions = $newAcquisitionFaultSessions
            acquisition_fault_artifact = $acquisitionFaultArtifact
            preservation_artifact = $null
        } | ConvertTo-Json -Depth 6
        exit 0
    }

    $transferFileCount = 0
    foreach ($sessionId in $newSessionIds) {
        $fetchArgs = @(
            "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $transferScript,
            "audit", "-SessionId", $sessionId, "-Media", $mediaRoot
        )
        if ($RemoteRecordingRoot) {
            $fetchArgs += @("-RemoteRecordingRoot", $RemoteRecordingRoot)
        }
        $fetch = Invoke-JsonNative -Command "powershell" -Arguments $fetchArgs -FailureMessage "Pre-truth audit fetch failed for $sessionId"
        $transferFileCount += @($fetch.files).Count
    }

    $firstStamp = Get-SessionStamp $newSessionIds[0]
    $lastStamp = Get-SessionStamp $newSessionIds[-1]
    $outputPath = if ($Output) {
        Resolve-RepoPath $Output
    }
    else {
        Join-Path $frozenRoot "audit_preservation_${firstStamp}_${lastStamp}_v1.json"
    }
    if (Test-Path -LiteralPath $outputPath) {
        throw "Refusing to rewrite existing frozen preservation artifact: $outputPath"
    }

    $seed = "audit-preservation-${firstStamp}-${lastStamp}-v1"
    $freezeArgs = @(
        "-m", $harnessModule,
        "freeze-media-selection",
        "--recording-root", $mediaRoot,
        "--output", $outputPath,
        "--seed", $seed,
        "--minimum-fps", "15",
        "--session-count", [string]$newSessionIds.Count,
        "--audit-only",
        "--preservation-only"
    )
    foreach ($sessionId in $newSessionIds) {
        $freezeArgs += @("--session-id", $sessionId)
    }
    $freeze = Invoke-JsonNative -Command $python -Arguments $freezeArgs -FailureMessage "Audit preservation freeze failed"

    $screenResult = $null
    if ($Screen) {
        $screenDir = Join-Path (Resolve-RepoPath "output/passage_validation") "audit_screen_${firstStamp}_${lastStamp}"
        if (Test-Path -LiteralPath $screenDir) {
            throw "Refusing to replace existing audit screen output: $screenDir"
        }
        $review = Invoke-JsonNative -Command $python -Arguments @(
            "-m", $harnessModule,
            "review",
            "--selection", $outputPath,
            "--media", $mediaRoot,
            "--output-dir", $screenDir
        ) -FailureMessage "Candidate-blind audit motion screen failed"
        $motionPath = Resolve-RepoPath ([string]$review.motion_screen)
        if (-not (Test-Path -LiteralPath $motionPath -PathType Leaf)) {
            throw "Candidate-blind audit motion screen did not write its motion record: $motionPath"
        }
        $motion = Get-Content -LiteralPath $motionPath -Raw -Encoding UTF8 | ConvertFrom-Json
        $ranked = @(
            $motion.units |
                Sort-Object -Property @{ Expression = { [double]$_.handoff_motion_score }; Descending = $true } |
                Select-Object unit_id, shard, started_at, finished_at, handoff_motion_score, entry_handoff_motion_score, exit_handoff_motion_score, entry_handoff_motion_from, entry_handoff_motion_to, exit_handoff_motion_from, exit_handoff_motion_to
        )
        $screenResult = [pscustomobject]@{
            ran = $true
            safe_for_ranking = $true
            purpose = "candidate-blind positive-discovery triage only; not physical truth"
            output_dir = $screenDir
            motion_screen = $motionPath
            unit_count = $ranked.Count
            top_handoff_motion_score = if ($ranked.Count) { [double]$ranked[0].handoff_motion_score } else { 0.0 }
            cross_unit_handoff = $motion.cross_unit_handoff
            fragmented_occurrence_count = [int]$plan.summary.fragmented_new_occurrence_count
            ranked_units = $ranked
        }
    }

    [pscustomobject]@{
        mode = "preserve-new-audits"
        plan_only = $false
        changed = $true
        summary = $plan.summary
        new_session_ids = $newSessionIds
        new_acquisition_fault_sessions = $newAcquisitionFaultSessions
        transfer_file_count = $transferFileCount
        acquisition_fault_artifact = $acquisitionFaultArtifact
        preservation_artifact = [pscustomobject]@{
            path = [string]$freeze.selection
            sha256 = [string]$freeze.sha256
            session_count = $newSessionIds.Count
        }
        screen = $screenResult
    } | ConvertTo-Json -Depth 8
}
finally {
    Remove-Item -LiteralPath $tempRoot -Recurse -Force -ErrorAction SilentlyContinue
    if ($null -ne $preservationLock) {
        $preservationLock.Dispose()
    }
}
