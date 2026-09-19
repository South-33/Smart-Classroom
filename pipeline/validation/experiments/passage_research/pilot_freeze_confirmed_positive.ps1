<#
.SYNOPSIS
Freeze one candidate-blind confirmed prospective crossing and stop collection at the fixed truth target.

.DESCRIPTION
This is the short reviewer path after a candidate-blind scout sheet has been
visually confirmed. The reviewer supplies one or more exact crossing intervals.
If the single-session blind selection/template has not been prepared yet, this
command prepares it automatically, then writes sampled positive truth through
the Python evidence harness. It never opens candidate output.

If this truth reaches the active policy's fixed camera-only crossing target,
the command immediately invokes the guarded truth-target close transaction.
That transaction pauses collection first and, when earlier chronology still
needs exhaustive cleanup, returns the exact cleanup queue without prematurely
freezing a cohort boundary.
#>
param(
    [Parameter(Mandatory = $true)]
    [Alias("session-id")]
    [string]$SessionId,

    [Parameter(Mandatory = $true)]
    [string[]]$Crossing,

    [Alias("confirm-visible-crossing")]
    [switch]$ConfirmVisibleCrossing,

    [Alias("review-note")]
    [string]$ReviewNote = "candidate-blind visible physical crossing confirmed",

    [Alias("review-root")]
    [string]$ReviewRoot = "output/passage_validation",

    [string]$Media = "output/automatic_recordings",

    [Alias("frozen-dir")]
    [string]$FrozenDir = "pipeline/validation/experiments/passage_research/frozen",

    [string]$Policy = "",

    [Alias("no-auto-pause")]
    [switch]$NoAutoPause
)

$ErrorActionPreference = "Stop"
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..\..\..")).Path
$python = Join-Path $repoRoot ".venv\Scripts\python.exe"
$policyHelper = Join-Path $PSScriptRoot "pilot_policy.ps1"
$closeScript = Join-Path $PSScriptRoot "pilot_close_at_truth_target.ps1"
$reviewScript = Join-Path $PSScriptRoot "pilot_prospective_audit_review.ps1"
$salvageScript = Join-Path $PSScriptRoot "pilot_freeze_positive_salvage.ps1"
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
        throw "Cannot derive prospective truth artifact name from session ID: $Value"
    }
    return "$($Matches[1])_$($Matches[2])"
}

if (-not $ConfirmVisibleCrossing) {
    throw "Refusing positive truth without -ConfirmVisibleCrossing."
}
$Crossing = @(
    foreach ($value in $Crossing) {
        foreach ($token in ([string]$value -split '\s+')) {
            if ($token) { $token }
        }
    }
)
if (-not $Crossing.Count) {
    throw "At least one -Crossing direction:start_seconds:end_seconds value is required."
}
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    throw "Python virtual environment is missing: $python"
}
foreach ($required in @($policyHelper, $closeScript, $reviewScript, $salvageScript)) {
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
    throw "Refusing positive truth while the frozen evidence chain has errors."
}
if ([int]$prospective.summary.candidate_score_artifact_count -ne 0) {
    throw "Refusing positive truth after candidate score output has been opened."
}

$matching = @(
    $prospective.audits | Where-Object {
        @($_.session_ids | ForEach-Object { [string]$_ }) -contains $SessionId
    }
)
$autoPreparation = $null
if ($matching.Count -eq 0) {
    $prepared = Invoke-JsonNative -Command "powershell" -Arguments @(
        "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $reviewScript,
        "-Media", $mediaRoot,
        "-FrozenDir", $frozenRoot,
        "-Policy", $policyPath,
        "-ReviewRoot", $reviewRootPath,
        "-SessionId", $SessionId,
        "-PositiveOnly"
    ) -FailureMessage "Automatic candidate-blind positive review preparation failed"
    $autoPreparation = [pscustomobject]@{
        performed = $true
        changed = [bool]$prepared.changed
        candidate_window_count = [int]$prepared.candidate_window_count
        selected_session_ids = @($prepared.selected_session_ids)
        annotations_path = [string]$prepared.annotations.path
    }
    $prospective = Invoke-JsonNative -Command $python -Arguments @(
        "-m", $harnessModule,
        "prospective-audit-status",
        "--frozen-dir", $frozenRoot,
        "--policy", $policyPath
    ) -FailureMessage "Prospective audit status refresh after positive review preparation failed"
    $matching = @(
        $prospective.audits | Where-Object {
            @($_.session_ids | ForEach-Object { [string]$_ }) -contains $SessionId
        }
    )
}
$salvageCandidates = @(
    $prospective.positive_salvage_candidates | Where-Object {
        [string]$_.session_id -eq $SessionId
    }
)
if ($salvageCandidates.Count -eq 1) {
    $salvage = Invoke-JsonNative -Command "powershell" -Arguments @(
        "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $salvageScript,
        "-SessionId", $SessionId,
        "-Media", $mediaRoot,
        "-FrozenDir", $frozenRoot,
        "-Policy", $policyPath,
        "-ReviewRoot", $reviewRootPath
    ) -FailureMessage "Automatic positive-salvage review preparation failed"
    [pscustomobject]@{
        schema_version = 1
        mode = "pilot-passage-freeze-confirmed-positive-routed-to-salvage"
        changed = [bool]$salvage.selection.preparation
        session_id = $SessionId
        reason = "saved camera timing or acquisition fault makes this session negative-incapable; visible positives remain salvageable"
        requested_crossings_not_frozen = @($Crossing)
        auto_preparation = $autoPreparation
        salvage_review = $salvage
        next_action = [string]$salvage.next_action
    } | ConvertTo-Json -Depth 16
    exit 0
}
if ($matching.Count -ne 1) {
    throw "Confirmed positive session must resolve to exactly one frozen prospective review selection: $SessionId"
}
$audit = $matching[0]
$selectionSessions = @($audit.session_ids | ForEach-Object { [string]$_ })
if ($selectionSessions.Count -ne 1 -or $selectionSessions[0] -ne $SessionId) {
    throw "Confirmed positive fast path requires the single-session selection created by prospective-review -PositiveOnly."
}
$selectionPath = [System.IO.Path]::GetFullPath([string]$audit.path)
if (-not (Test-Path -LiteralPath $selectionPath -PathType Leaf)) {
    throw "Frozen prospective review selection is missing: $selectionPath"
}

$positiveReviewDir = Join-Path $reviewRootPath "prospective_audit_review_${stamp}_${stamp}_positive_only_v1"
$annotationsPath = Join-Path $positiveReviewDir "annotations.json"
if (-not (Test-Path -LiteralPath $annotationsPath -PathType Leaf)) {
    $prepared = Invoke-JsonNative -Command "powershell" -Arguments @(
        "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $reviewScript,
        "-Media", $mediaRoot,
        "-FrozenDir", $frozenRoot,
        "-Policy", $policyPath,
        "-ReviewRoot", $reviewRootPath,
        "-SessionId", $SessionId,
        "-PositiveOnly"
    ) -FailureMessage "Automatic candidate-blind positive annotation preparation failed"
    $autoPreparation = [pscustomobject]@{
        performed = $true
        changed = [bool]$prepared.changed
        candidate_window_count = [int]$prepared.candidate_window_count
        selected_session_ids = @($prepared.selected_session_ids)
        annotations_path = [string]$prepared.annotations.path
    }
    if (-not (Test-Path -LiteralPath $annotationsPath -PathType Leaf)) {
        throw "Automatic positive-only review preparation did not create the required annotation template: $annotationsPath"
    }
}
$truthPath = Join-Path $frozenRoot "prospective_audit_review_${stamp}_${stamp}_positive_truth_v1.json"
$positiveMineV5Index = Join-Path $reviewRootPath "prospective_audit_review_${stamp}_${stamp}_positive_mine_v5\index.json"
$positiveMineV4Index = Join-Path $reviewRootPath "prospective_audit_review_${stamp}_${stamp}_positive_mine_v4\index.json"
$positiveMineV3Index = Join-Path $reviewRootPath "prospective_audit_review_${stamp}_${stamp}_positive_mine_v3\index.json"
$positiveMineV2Index = Join-Path $reviewRootPath "prospective_audit_review_${stamp}_${stamp}_positive_mine_v2\index.json"
$positiveMineV1Index = Join-Path $reviewRootPath "prospective_audit_review_${stamp}_${stamp}_positive_mine_v1\index.json"
$positiveMineIndex = if (Test-Path -LiteralPath $positiveMineV5Index -PathType Leaf) {
    $positiveMineV5Index
} elseif (Test-Path -LiteralPath $positiveMineV4Index -PathType Leaf) {
    $positiveMineV4Index
} elseif (Test-Path -LiteralPath $positiveMineV3Index -PathType Leaf) {
    $positiveMineV3Index
} elseif (Test-Path -LiteralPath $positiveMineV2Index -PathType Leaf) {
    $positiveMineV2Index
} elseif (Test-Path -LiteralPath $positiveMineV1Index -PathType Leaf) {
    $positiveMineV1Index
} else {
    throw "Candidate-blind positive review evidence index is missing: $positiveMineV5Index (or legacy v4/v3/v2/v1 index)"
}

$freezeArgs = @(
    "-m", $harnessModule,
    "freeze-confirmed-positive-truth",
    "--selection", $selectionPath,
    "--annotations", $annotationsPath,
    "--output", $truthPath,
    "--session-id", $SessionId,
    "--review-note", $ReviewNote,
    "--review-evidence", $positiveMineIndex,
    "--confirm-visible-crossing"
)
foreach ($value in $Crossing) {
    $parts = @($value.Split(':'))
    if ($parts.Count -ne 3 -or $parts[0] -notin @("entry", "exit")) {
        throw "Invalid -Crossing '$value'. Use entry:start_seconds:end_seconds or exit:start_seconds:end_seconds."
    }
    $freezeArgs += @("--crossing", $parts[0], $parts[1], $parts[2])
}
$truth = Invoke-JsonNative -Command $python -Arguments $freezeArgs -FailureMessage "Confirmed prospective positive truth freeze failed"

$prospectiveAfter = Invoke-JsonNative -Command $python -Arguments @(
    "-m", $harnessModule,
    "prospective-audit-status",
    "--frozen-dir", $frozenRoot,
    "--policy", $policyPath
) -FailureMessage "Post-truth prospective audit status failed"

$autoPause = $null
if (
    -not $NoAutoPause -and
    [bool]$prospectiveAfter.summary.truth_target_reached -and
    $null -eq $prospectiveAfter.collection_closure
) {
    $autoPause = Invoke-JsonNative -Command "powershell" -Arguments @(
        "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $closeScript
    ) -FailureMessage "Automatic truth-target pause failed"
}

[pscustomobject]@{
    schema_version = 1
    mode = "pilot-passage-freeze-confirmed-positive"
    changed = -not [bool]$truth.reused
    session_id = $SessionId
    auto_preparation = $autoPreparation
    truth = [pscustomobject]@{
        path = $truthPath
        truth_crossings = [int]$truth.summary.truth_crossings
        entries = [int]$truth.summary.entries
        exits = [int]$truth.summary.exits
        exhaustive = $false
        reused = [bool]$truth.reused
    }
    prospective = [pscustomobject]@{
        frozen_truth_crossings = [int]$prospectiveAfter.summary.frozen_truth_crossings
        truth_crossing_target = [int]$prospectiveAfter.summary.truth_crossing_target
        truth_crossings_remaining = [int]$prospectiveAfter.summary.truth_crossings_remaining
        truth_target_reached = [bool]$prospectiveAfter.summary.truth_target_reached
        candidate_cutoff_session_id = [string]$prospectiveAfter.summary.truth_cutoff_candidate_session_id
        truth_cutoff_chronology_complete = [bool]$prospectiveAfter.summary.truth_cutoff_chronology_complete
    }
    auto_pause = $autoPause
    next_action = if ($null -ne $autoPause) {
        if ($null -ne $autoPause.truth_cleanup -and [bool]$autoPause.truth_cleanup.required) {
            [string]$autoPause.next_action
        } else {
            ".\dev.ps1 validate pilot-passage acceptance-status"
        }
    }
    elseif ([bool]$prospectiveAfter.summary.truth_target_reached) {
        ".\dev.ps1 validate pilot-passage close-at-truth-target"
    }
    else {
        ".\dev.ps1 validate pilot-passage positive-scout"
    }
} | ConvertTo-Json -Depth 16
