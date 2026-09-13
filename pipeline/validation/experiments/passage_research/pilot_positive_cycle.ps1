<#
.SYNOPSIS
Preserve and candidate-blind screen newly completed ordinary recorder sessions.

.DESCRIPTION
This is the positive-discovery companion to the independent audit cycle. It
uses only the zero-content generic recording completion marker for remote
discovery, excludes validation audits, fetches only camera A/B, timing, and the
generic completion marker, freezes exact bytes, then runs pixel/timing-only
cross-camera motion triage. It never opens manifest.json, samples.jsonl,
trigger reasons, tracks, identities, or passage output.

Ordinary recordings are positive-discovery evidence only. High-rate cadence does not
promote event-triggered footage into an absence/recall denominator; that requires
independent validation-audit provenance.
This command never creates negative truth or population recall claims.
#>
param(
    [string]$Media = "output/automatic_recordings",

    [Alias("frozen-dir")]
    [string]$FrozenDir = "pipeline/validation/experiments/passage_research/frozen",

    [string]$Output = "",

    [Alias("remote-recording-root")]
    [string]$RemoteRecordingRoot = "",

    [Alias("plan-only")]
    [switch]$PlanOnly,

    [Alias("session-limit")]
    [ValidateRange(1, 100)]
    [int]$SessionLimit = 24,

    [Alias("sample-interval-seconds")]
    [ValidateRange(0.05, 10.0)]
    [double]$SampleIntervalSeconds = 0.25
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
        throw "Cannot derive positive-discovery artifact name from session ID: $SessionId"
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

$tempRoot = Join-Path ([System.IO.Path]::GetTempPath()) "smartcampus-positive-cycle-$PID-$([guid]::NewGuid().ToString('N'))"
New-Item -ItemType Directory -Force -Path $tempRoot | Out-Null
try {
    $inboxArgs = @(
        "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $transferScript,
        "recording-inbox"
    )
    if ($RemoteRecordingRoot) {
        $inboxArgs += @("-RemoteRecordingRoot", $RemoteRecordingRoot)
    }
    $inbox = Invoke-JsonNative -Command "powershell" -Arguments $inboxArgs -FailureMessage "Ordinary recording inbox discovery failed"
    $inboxPath = Join-Path $tempRoot "recording-inbox.json"
    $inbox | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $inboxPath -Encoding UTF8

    $plan = Invoke-JsonNative -Command $python -Arguments @(
        "-m", $harnessModule,
        "recording-discovery-plan",
        "--inbox", $inboxPath,
        "--frozen-dir", $frozenRoot
    ) -FailureMessage "Ordinary positive-discovery planning failed"

    $allNewSessionIds = @($plan.new_session_ids | ForEach-Object { [string]$_ })
    # Wrap the conditional itself so PowerShell cannot unwrap a one-item result
    # into a scalar string. Scalar indexing would turn session[0] into the
    # first character (for example "2") when deriving the artifact name.
    $selectedSessionIds = @(
        if ($allNewSessionIds.Count -gt $SessionLimit) {
            $allNewSessionIds[0..($SessionLimit - 1)]
        }
        else {
            $allNewSessionIds
        }
    )
    $deferredCount = $allNewSessionIds.Count - $selectedSessionIds.Count

    if ($PlanOnly -or -not $selectedSessionIds.Count) {
        [pscustomobject]@{
            mode = "positive-cycle"
            plan_only = [bool]$PlanOnly
            changed = $false
            summary = $plan.summary
            selected_session_ids = $selectedSessionIds
            deferred_session_count = $deferredCount
            selection = $null
            screen = $null
        } | ConvertTo-Json -Depth 7
        exit 0
    }

    $transferFileCount = 0
    foreach ($sessionId in $selectedSessionIds) {
        $fetchArgs = @(
            "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $transferScript,
            "blind", "-SessionId", $sessionId, "-Media", $mediaRoot
        )
        if ($RemoteRecordingRoot) {
            $fetchArgs += @("-RemoteRecordingRoot", $RemoteRecordingRoot)
        }
        $fetch = Invoke-JsonNative -Command "powershell" -Arguments $fetchArgs -FailureMessage "Pre-truth ordinary recording fetch failed for $sessionId"
        $transferFileCount += @($fetch.files).Count
    }

    $firstStamp = Get-SessionStamp $selectedSessionIds[0]
    $lastStamp = Get-SessionStamp $selectedSessionIds[-1]
    $outputPath = if ($Output) {
        Resolve-RepoPath $Output
    }
    else {
        Join-Path $frozenRoot "ordinary_positive_discovery_${firstStamp}_${lastStamp}_v1.json"
    }
    if (Test-Path -LiteralPath $outputPath) {
        throw "Refusing to rewrite existing frozen positive-discovery selection: $outputPath"
    }

    $seed = "ordinary-positive-discovery-${firstStamp}-${lastStamp}-v1"
    $freezeArgs = @(
        "-m", $harnessModule,
        "freeze-media-selection",
        "--recording-root", $mediaRoot,
        "--output", $outputPath,
        "--seed", $seed,
        "--minimum-fps", "2",
        "--session-count", [string]$selectedSessionIds.Count
    )
    foreach ($sessionId in $selectedSessionIds) {
        $freezeArgs += @("--session-id", $sessionId)
    }
    $freeze = Invoke-JsonNative -Command $python -Arguments $freezeArgs -FailureMessage "Ordinary positive-discovery freeze failed"

    $screenDir = Join-Path (Resolve-RepoPath "output/passage_validation") "ordinary_screen_${firstStamp}_${lastStamp}"
    if (Test-Path -LiteralPath $screenDir) {
        throw "Refusing to replace existing ordinary positive-discovery screen: $screenDir"
    }
    $review = Invoke-JsonNative -Command $python -Arguments @(
        "-m", $harnessModule,
        "review",
        "--selection", $outputPath,
        "--media", $mediaRoot,
        "--output-dir", $screenDir,
        "--sample-interval-seconds", [string]$SampleIntervalSeconds
    ) -FailureMessage "Ordinary candidate-blind motion screen failed"

    $motionPath = Resolve-RepoPath ([string]$review.motion_screen)
    if (-not (Test-Path -LiteralPath $motionPath -PathType Leaf)) {
        throw "Ordinary candidate-blind motion screen did not write its motion record: $motionPath"
    }
    $motion = Get-Content -LiteralPath $motionPath -Raw -Encoding UTF8 | ConvertFrom-Json
    $ranked = @(
        $motion.units |
            Sort-Object -Property @{ Expression = { [double]$_.handoff_motion_score }; Descending = $true } |
            Select-Object unit_id, shard, started_at, finished_at, handoff_motion_score, entry_handoff_motion_score, exit_handoff_motion_score, entry_handoff_motion_from, entry_handoff_motion_to, exit_handoff_motion_from, exit_handoff_motion_to
    )
    $rankedBoundaries = @(
        $motion.review_boundaries |
            Sort-Object -Property @{ Expression = { [double]$_.handoff_motion_score }; Descending = $true }
    )
    $unitTop = if ($ranked.Count) { [double]$ranked[0].handoff_motion_score } else { 0.0 }
    $boundaryTop = if ($rankedBoundaries.Count) { [double]$rankedBoundaries[0].handoff_motion_score } else { 0.0 }
    $crossTop = if ($null -ne $motion.cross_unit_handoff) { [double]$motion.cross_unit_handoff.handoff_motion_score } else { 0.0 }

    [pscustomobject]@{
        mode = "positive-cycle"
        plan_only = $false
        changed = $true
        summary = $plan.summary
        selected_session_ids = $selectedSessionIds
        deferred_session_count = $deferredCount
        transfer_file_count = $transferFileCount
        selection = [pscustomobject]@{
            path = [string]$freeze.selection
            sha256 = [string]$freeze.sha256
            summary = $freeze.summary
        }
        screen = [pscustomobject]@{
            purpose = "candidate-blind positive-discovery triage only; not physical truth"
            output_dir = $screenDir
            motion_screen = $motionPath
            unit_count = $ranked.Count
            review_boundary_count = $rankedBoundaries.Count
            top_unit_handoff_motion_score = $unitTop
            top_review_boundary_handoff_motion_score = $boundaryTop
            cross_unit_handoff = $motion.cross_unit_handoff
            top_handoff_motion_score = [math]::Max([math]::Max($unitTop, $boundaryTop), $crossTop)
            ranked_review_boundaries = $rankedBoundaries
            ranked_units = $ranked
        }
    } | ConvertTo-Json -Depth 9
}
finally {
    Remove-Item -LiteralPath $tempRoot -Recurse -Force -ErrorAction SilentlyContinue
}
