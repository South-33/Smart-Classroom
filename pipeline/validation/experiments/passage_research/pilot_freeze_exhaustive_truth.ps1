<#
.SYNOPSIS
Finalize one fully reviewed prospective audit without manual artifact-path bookkeeping.

.DESCRIPTION
Use this only after every saved synchronized camera pair in the prepared
prospective review packet has actually been checked. Choose exactly one branch:

  -ConfirmNoCrossings
      Freeze exhaustive zero-crossing truth.

  -ConfirmReviewedEveryFrame [-Crossing entry:start:end ...] [-UseReviewBookmarks]
      Freeze exhaustive positive/mixed truth. Existing sampled positives for
      the same immutable selection are carried forward automatically and cannot
      be changed or removed. Any -Crossing values are additional crossings found
      during the exhaustive pass. -UseReviewBookmarks imports non-authoritative,
      hash-bound E/X bookmarks written by the exact-source review player.

When the active cohort is already paused at its raw truth target, successful
truth freeze automatically reruns the guarded close transaction. The result
therefore points directly to the next unresolved audit or freezes the exact
final cutoff when chronology is complete.
#>
param(
    [Parameter(Mandatory = $true)]
    [Alias("session-id")]
    [string]$SessionId,

    [Alias("confirm-no-crossings")]
    [switch]$ConfirmNoCrossings,

    [Alias("confirm-reviewed-every-frame")]
    [switch]$ConfirmReviewedEveryFrame,

    [string[]]$Crossing = @(),

    [Alias("use-review-bookmarks")]
    [switch]$UseReviewBookmarks,

    [Alias("review-note")]
    [string]$ReviewNote = "reviewed every saved synchronized camera pair",

    [Alias("review-root")]
    [string]$ReviewRoot = "output/passage_validation",

    [string]$Media = "output/automatic_recordings",

    [Alias("frozen-dir")]
    [string]$FrozenDir = "pipeline/validation/experiments/passage_research/frozen",

    [string]$Policy = "",

    [Alias("no-auto-close")]
    [switch]$NoAutoClose
)

$ErrorActionPreference = "Stop"
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..\..\..")).Path
$python = Join-Path $repoRoot ".venv\Scripts\python.exe"
$policyHelper = Join-Path $PSScriptRoot "pilot_policy.ps1"
$closeScript = Join-Path $PSScriptRoot "pilot_close_at_truth_target.ps1"
$harnessModule = "pipeline.validation.experiments.passage_research.pilot_auto_passage_harness"

function Resolve-RepoPath {
    param([Parameter(Mandatory = $true)][string]$Path)
    if ([System.IO.Path]::IsPathRooted($Path)) { return [System.IO.Path]::GetFullPath($Path) }
    return [System.IO.Path]::GetFullPath((Join-Path $repoRoot $Path))
}

function Invoke-JsonNative {
    param(
        [Parameter(Mandatory = $true)][string]$Command,
        [Parameter(Mandatory = $true)][object[]]$Arguments,
        [Parameter(Mandatory = $true)][string]$FailureMessage
    )
    $lines = @(& $Command @Arguments)
    if ($LASTEXITCODE -ne 0) { throw "$FailureMessage (exit $LASTEXITCODE)" }
    $text = ($lines | ForEach-Object { [string]$_ }) -join "`n"
    if (-not $text.Trim()) { throw "$FailureMessage returned no JSON output." }
    try { return $text | ConvertFrom-Json }
    catch { throw "$FailureMessage returned invalid JSON: $($_.Exception.Message)" }
}

function Get-SessionStamp {
    param([Parameter(Mandatory = $true)][string]$Value)
    if ($Value -notmatch '^(\d{8})_(\d{6})_[A-Za-z0-9]+$') {
        throw "Cannot derive prospective exhaustive truth artifact name from session ID: $Value"
    }
    return "$($Matches[1])_$($Matches[2])"
}

if ($ConfirmNoCrossings -eq $ConfirmReviewedEveryFrame) {
    throw "Choose exactly one of -ConfirmNoCrossings or -ConfirmReviewedEveryFrame."
}
if ($ConfirmNoCrossings -and $Crossing.Count) {
    throw "-Crossing cannot be combined with -ConfirmNoCrossings."
}
if ($ConfirmNoCrossings -and $UseReviewBookmarks) {
    throw "-UseReviewBookmarks cannot be combined with -ConfirmNoCrossings."
}
if ($UseReviewBookmarks -and -not $ConfirmReviewedEveryFrame) {
    throw "-UseReviewBookmarks requires -ConfirmReviewedEveryFrame."
}
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    throw "Python virtual environment is missing: $python"
}
foreach ($required in @($policyHelper, $closeScript)) {
    if (-not (Test-Path -LiteralPath $required -PathType Leaf)) {
        throw "Required prospective truth helper is missing: $required"
    }
}

. $policyHelper
$policyPath = if ($Policy) {
    Resolve-RepoPath $Policy
}
else {
    [string](Get-PilotActiveProspectivePolicy -RepoRoot $repoRoot).path
}
$frozenRoot = Resolve-RepoPath $FrozenDir
$reviewRootPath = Resolve-RepoPath $ReviewRoot
$mediaRoot = Resolve-RepoPath $Media
$stamp = Get-SessionStamp $SessionId

$prospective = Invoke-JsonNative -Command $python -Arguments @(
    "-m", $harnessModule,
    "prospective-audit-status",
    "--frozen-dir", $frozenRoot,
    "--policy", $policyPath
) -FailureMessage "Prospective audit status failed"

if ([int]$prospective.summary.chain_error_count -ne 0) {
    throw "Refusing exhaustive truth while the frozen evidence chain has errors."
}
if ([int]$prospective.summary.candidate_score_artifact_count -ne 0) {
    throw "Refusing exhaustive truth after candidate score output has been opened."
}

$matching = @(
    $prospective.audits | Where-Object {
        @($_.session_ids | ForEach-Object { [string]$_ }) -contains $SessionId
    }
)
if ($matching.Count -ne 1) {
    throw "Exhaustive truth session must resolve to exactly one prospective review selection: $SessionId"
}
$audit = $matching[0]
$selectionSessions = @($audit.session_ids | ForEach-Object { [string]$_ })
if ($selectionSessions.Count -ne 1 -or $selectionSessions[0] -ne $SessionId) {
    throw "High-level exhaustive finalizer currently requires a single-session prospective review selection."
}
$selectionPath = [System.IO.Path]::GetFullPath([string]$audit.path)
if (-not (Test-Path -LiteralPath $selectionPath -PathType Leaf)) {
    throw "Frozen prospective review selection is missing: $selectionPath"
}

$existingExhaustive = @(
    $audit.truth_artifacts | Where-Object {
        @($_.reviewed_segments | Where-Object {
            [string]$_.session_id -eq $SessionId -and [bool]$_.exhaustive_for_physical_crossings
        }).Count -gt 0
    }
)

$legacyReviewDir = Join-Path $reviewRootPath "prospective_audit_review_${stamp}_${stamp}_every_frame_v1"
$compactReviewDir = Join-Path $reviewRootPath "prospective_audit_review_${stamp}_${stamp}_every_frame_v2"
$legacyReviewIndex = Join-Path $legacyReviewDir "index.json"
$compactReviewIndex = Join-Path $compactReviewDir "index.json"
$reviewDir = if (Test-Path -LiteralPath $legacyReviewIndex -PathType Leaf) {
    $legacyReviewDir
} elseif (Test-Path -LiteralPath $compactReviewIndex -PathType Leaf) {
    $compactReviewDir
} elseif (Test-Path -LiteralPath $legacyReviewDir) {
    $legacyReviewDir
} else {
    $compactReviewDir
}
$reviewIndex = Join-Path $reviewDir "index.json"
$reviewBookmarks = Join-Path $reviewDir "review_bookmarks.json"
if (-not $existingExhaustive.Count -and -not (Test-Path -LiteralPath $reviewIndex -PathType Leaf)) {
    throw "Every-frame review packet is missing. Prepare it first with .\dev.ps1 validate pilot-passage prospective-review -SessionId $SessionId (or -UpgradeSessionId $SessionId for a sampled positive): $reviewIndex"
}

$priorTruthPaths = @(
    $audit.truth_artifacts |
        Where-Object {
            -not (@($_.reviewed_segments | Where-Object {
                [string]$_.session_id -eq $SessionId -and [bool]$_.exhaustive_for_physical_crossings
            }).Count -gt 0)
        } |
        ForEach-Object { [System.IO.Path]::GetFullPath([string]$_.path) }
)
$priorPositiveCount = [int](
    @($audit.truth_artifacts | ForEach-Object { @($_.crossings).Count } | Measure-Object -Sum).Sum
)
if ($ConfirmNoCrossings -and $priorPositiveCount -gt 0) {
    throw "This session already has sampled positive truth. Use -ConfirmReviewedEveryFrame so prior positives are carried forward during exhaustive upgrade."
}
if ($UseReviewBookmarks -and -not (Test-Path -LiteralPath $reviewBookmarks -PathType Leaf)) {
    throw "Review bookmarks are missing. Run the exact-source review player and mark crossings with E/X first: $reviewBookmarks"
}
if ($ConfirmReviewedEveryFrame -and -not $priorTruthPaths.Count -and -not $Crossing.Count -and -not $UseReviewBookmarks) {
    throw "No prior positive truth exists and no new crossing source was supplied. Use -ConfirmNoCrossings for an exhaustive zero-crossing audit, add -Crossing, or use -UseReviewBookmarks."
}

if ($existingExhaustive.Count) {
    $truthPath = [string]$existingExhaustive[0].path
    $truthSummary = [pscustomobject]@{
        reused = $true
        path = $truthPath
        truth_crossings = [int]$existingExhaustive[0].truth_crossings
    }
}
elseif ($ConfirmNoCrossings) {
    $annotationsPath = Join-Path $reviewDir "negative_annotations.json"
    $truthPath = Join-Path $frozenRoot "prospective_audit_review_${stamp}_${stamp}_negative_truth_v1.json"
    $truth = Invoke-JsonNative -Command $python -Arguments @(
        "-m", $harnessModule,
        "freeze-negative-truth",
        "--selection", $selectionPath,
        "--review-index", $reviewIndex,
        "--media", $mediaRoot,
        "--annotations", $annotationsPath,
        "--output", $truthPath,
        "--review-note", $ReviewNote,
        "--confirm-no-crossings"
    ) -FailureMessage "Prospective exhaustive negative truth freeze failed"
    $truthSummary = [pscustomobject]@{
        reused = $false
        path = $truthPath
        truth_crossings = [int]$truth.summary.truth_crossings
    }
}
else {
    $annotationsPath = Join-Path $reviewDir "final_exhaustive_annotations.json"
    $truthPath = Join-Path $frozenRoot "prospective_audit_review_${stamp}_${stamp}_exhaustive_truth_v1.json"
    $prepareArgs = @(
        "-m", $harnessModule,
        "prepare-exhaustive-truth-annotations",
        "--selection", $selectionPath,
        "--output", $annotationsPath,
        "--session-id", $SessionId,
        "--review-note", $ReviewNote,
        "--confirm-reviewed-every-frame"
    )
    foreach ($priorTruthPath in $priorTruthPaths) {
        $prepareArgs += @("--prior-truth", $priorTruthPath)
    }
    if ($UseReviewBookmarks) {
        $prepareArgs += @(
            "--review-index", $reviewIndex,
            "--review-bookmarks", $reviewBookmarks
        )
    }
    foreach ($value in $Crossing) {
        $parts = @($value.Split(':'))
        if ($parts.Count -ne 3 -or $parts[0] -notin @("entry", "exit")) {
            throw "Invalid -Crossing '$value'. Use entry:start_seconds:end_seconds or exit:start_seconds:end_seconds."
        }
        $prepareArgs += @("--crossing", $parts[0], $parts[1], $parts[2])
    }
    [void](Invoke-JsonNative -Command $python -Arguments $prepareArgs -FailureMessage "Prospective exhaustive annotation preparation failed")

    $freezeArgs = @(
        "-m", $harnessModule,
        "freeze-reviewed-truth",
        "--selection", $selectionPath,
        "--review-index", $reviewIndex,
        "--media", $mediaRoot,
        "--annotations", $annotationsPath,
        "--output", $truthPath,
        "--confirm-reviewed-every-frame"
    )
    foreach ($priorTruthPath in $priorTruthPaths) {
        $freezeArgs += @("--prior-truth", $priorTruthPath)
    }
    $truth = Invoke-JsonNative -Command $python -Arguments $freezeArgs -FailureMessage "Prospective exhaustive truth freeze failed"
    $truthSummary = [pscustomobject]@{
        reused = $false
        path = $truthPath
        truth_crossings = [int]$truth.summary.truth_crossings
    }
}

$prospectiveAfter = Invoke-JsonNative -Command $python -Arguments @(
    "-m", $harnessModule,
    "prospective-audit-status",
    "--frozen-dir", $frozenRoot,
    "--policy", $policyPath
) -FailureMessage "Post-exhaustive prospective audit status failed"

$autoClose = $null
if (
    -not $NoAutoClose -and
    [bool]$prospectiveAfter.summary.truth_target_reached -and
    $null -eq $prospectiveAfter.collection_closure
) {
    $autoClose = Invoke-JsonNative -Command "powershell" -Arguments @(
        "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $closeScript
    ) -FailureMessage "Automatic truth-target cleanup/close failed"
}

[pscustomobject]@{
    schema_version = 1
    mode = "pilot-passage-freeze-exhaustive-truth"
    changed = -not [bool]$truthSummary.reused
    session_id = $SessionId
    truth = $truthSummary
    review_bookmarks = if ($UseReviewBookmarks) { $reviewBookmarks } else { $null }
    prospective = [pscustomobject]@{
        frozen_truth_crossings = [int]$prospectiveAfter.summary.frozen_truth_crossings
        truth_crossing_target = [int]$prospectiveAfter.summary.truth_crossing_target
        truth_target_reached = [bool]$prospectiveAfter.summary.truth_target_reached
        candidate_cutoff_session_id = [string]$prospectiveAfter.summary.truth_cutoff_candidate_session_id
        cutoff_session_id = [string]$prospectiveAfter.summary.truth_cutoff_session_id
        truth_cutoff_chronology_complete = [bool]$prospectiveAfter.summary.truth_cutoff_chronology_complete
    }
    auto_close = $autoClose
    next_action = if ($null -ne $autoClose) {
        if ($null -ne $autoClose.next_action) { [string]$autoClose.next_action }
        elseif ($null -ne $autoClose.acceptance) { ".\dev.ps1 validate pilot-passage acceptance-status" }
        else { ".\dev.ps1 validate pilot-passage close-at-truth-target" }
    }
    elseif ([bool]$prospectiveAfter.summary.truth_target_reached -and $null -eq $prospectiveAfter.collection_closure) {
        ".\dev.ps1 validate pilot-passage close-at-truth-target"
    }
    else {
        ".\dev.ps1 validate pilot-passage status"
    }
} | ConvertTo-Json -Depth 16
