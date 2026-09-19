<#
.SYNOPSIS
Prepare a prospective independent-audit review without opening candidate output.

.DESCRIPTION
Reads the frozen prospective audit policy, asks the Python harness for the next
preserved-but-unselected audits after the frozen boundary, or validates one
explicit preserved session selected from a candidate-blind scout. It freezes those exact
candidate-blind media bytes into a chronological review selection, and indexes
every saved synchronized A/B pair for candidate-blind visual truth review when the frozen
capture contract and saved source timing are truth-safe. A materially short
capture is closed as an acquisition fault immediately because the frozen
policy excludes it from review. A timing- or signal-disqualified full-duration
audit instead gets a candidate-blind positive-search packet first because a
visible crossing can still contribute positive recall truth even when absence
cannot be established.

This command deliberately stops before truth freeze and before fetch-live. It
never uses motion/activity ranking to decide inclusion.
#>
param(
    [string]$Media = "output/automatic_recordings",
    [Alias("frozen-dir")]
    [string]$FrozenDir = "pipeline/validation/experiments/passage_research/frozen",
    [string]$Policy = "",
    [Alias("review-root")]
    [string]$ReviewRoot = "output/passage_validation",
    [Alias("batch-size")]
    [ValidateRange(1, 24)]
    [int]$BatchSize = 1,
    [Alias("session-id")]
    [string]$SessionId = "",
    [Alias("positive-only")]
    [switch]$PositiveOnly,
    [Alias("upgrade-session-id")]
    [string]$UpgradeSessionId = "",
    [Alias("tiles-per-page")]
    [ValidateRange(1, 200)]
    [int]$TilesPerPage = 30,
    [ValidateRange(1, 10)]
    [int]$Columns = 3,
    [Alias("bundle-pages")]
    [ValidateRange(1, 30)]
    [int]$BundlePages = 15,
    [Alias("bundle-columns")]
    [ValidateRange(1, 10)]
    [int]$BundleColumns = 5,
    [Alias("build-bundles")]
    [switch]$BuildBundles,
    [Alias("assist-model")]
    [string]$AssistModel = "pipeline/src/smartcampus/person/models/yolo26n-pose.pt",
    [Alias("model-assist")]
    [switch]$ModelAssist = $true,
    [Alias("launch-player")]
    [switch]$LaunchPlayer,
    [Alias("reviewed-page-id")]
    [string[]]$ReviewedPageId = @(),
    [Alias("agent-summary")]
    [switch]$AgentSummary,
    [Alias("plan-only")]
    [switch]$PlanOnly
)

$ErrorActionPreference = "Stop"
$repoRoot = Resolve-Path (Join-Path $PSScriptRoot "..\..\..\..")
$python = Join-Path $repoRoot ".venv\Scripts\python.exe"
$harnessModule = "pipeline.validation.experiments.passage_research.pilot_auto_passage_harness"
. (Join-Path $PSScriptRoot "pilot_policy.ps1")

# powershell.exe -File can serialize a string[] argument forwarded through a
# wrapper as one whitespace-joined token. Review page IDs contain neither
# whitespace nor commas, so accept both native arrays and serialized lists.
$ReviewedPageId = @(
    $ReviewedPageId |
        ForEach-Object { @([string]$_ -split '[,\s]+') } |
        Where-Object { $_ }
)

if ($BuildBundles -and $BundleColumns -gt $BundlePages) {
    throw "BundleColumns cannot exceed BundlePages."
}
if ($PositiveOnly -and -not $SessionId) {
    throw "PositiveOnly requires one explicit -SessionId from candidate-blind scouting."
}
if ($UpgradeSessionId -and ($SessionId -or $PositiveOnly)) {
    throw "UpgradeSessionId cannot be combined with SessionId or PositiveOnly."
}
if ($PlanOnly -and $LaunchPlayer) {
    throw "LaunchPlayer cannot be combined with PlanOnly."
}
if ($PlanOnly -and $AgentSummary) {
    throw "AgentSummary cannot be combined with PlanOnly. PlanOnly selects work; AgentSummary summarizes an instantiated review packet."
}
if ($ReviewedPageId.Count -and $PositiveOnly) {
    throw "ReviewedPageId is only for exhaustive review, not PositiveOnly."
}
if ($ReviewedPageId.Count -and $PlanOnly) {
    throw "ReviewedPageId cannot be combined with PlanOnly."
}
if ($ReviewedPageId.Count -and -not ($SessionId -or $UpgradeSessionId)) {
    throw "ReviewedPageId requires one explicit SessionId or UpgradeSessionId."
}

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
    param([Parameter(Mandatory = $true)][string]$SessionId)
    if ($SessionId -notmatch '^(\d{8})_(\d{6})_[A-Za-z0-9]+$') {
        throw "Cannot derive prospective review artifact name from session ID: $SessionId"
    }
    return "$($Matches[1])_$($Matches[2])"
}

function Build-PositiveMine {
    param(
        [Parameter(Mandatory = $true)][string]$SelectionPath,
        [Parameter(Mandatory = $true)][string[]]$SessionIds,
        [Parameter(Mandatory = $true)][string]$FirstStamp,
        [Parameter(Mandatory = $true)][string]$LastStamp,
        [string]$PoseFallbackModel = ""
    )
    # v2 adds pose_scan_rate_hz to the locator parameter binding even when
    # production pose is disabled. Keep the old v1 cache immutable instead of
    # treating a safely stale navigation artifact as a hard review failure.
    $mineVersion = if ($PoseFallbackModel) { "v5" } else { "v2" }
    $outputDir = Join-Path $reviewRootPath "prospective_audit_review_${FirstStamp}_${LastStamp}_positive_mine_${mineVersion}"
    $args = @(
        "-m", $harnessModule,
        "positive-mine",
        "--selection", $SelectionPath,
        "--media", $mediaRoot,
        "--output-dir", $outputDir
    )
    foreach ($sessionId in $SessionIds) { $args += @("--session-id", $sessionId) }
    if ($PoseFallbackModel) { $args += @("--pose-fallback-model", $PoseFallbackModel) }
    $packet = Invoke-JsonNative -Command $python -Arguments $args -FailureMessage "Prospective cheap positive locator failed"
    return [pscustomobject]@{
        packet = $packet
        output_dir = $outputDir
    }
}

function Build-PositiveSearchPreparation {
    param(
        [Parameter(Mandatory = $true)][string]$SelectionPath,
        [Parameter(Mandatory = $true)][string]$FirstStamp,
        [Parameter(Mandatory = $true)][string]$LastStamp
    )
    $outputDir = Join-Path $reviewRootPath "prospective_audit_review_${FirstStamp}_${LastStamp}_positive_search_v1"
    $packet = Invoke-JsonNative -Command $python -Arguments @(
        "-m", $harnessModule,
        "positive-search",
        "--selection", $SelectionPath,
        "--media", $mediaRoot,
        "--output-dir", $outputDir
    ) -FailureMessage "Prospective positive-search packet generation failed"
    $motionReviewDir = Join-Path $outputDir "motion_review"
    $motionReview = Invoke-JsonNative -Command $python -Arguments @(
        "-m", $harnessModule,
        "review",
        "--selection", $SelectionPath,
        "--media", $mediaRoot,
        "--output-dir", $motionReviewDir,
        "--sample-interval-seconds", "0.25"
    ) -FailureMessage "Prospective positive-search motion review failed"
    return [pscustomobject]@{
        packet = $packet
        motion_review = $motionReview
        output_dir = $outputDir
    }
}

if (-not (Test-Path -LiteralPath $python -PathType Leaf)) { throw "Python virtual environment is missing: $python" }
$policyPath = if ($Policy) {
    Resolve-RepoPath $Policy
}
else {
    [string](Get-PilotActiveProspectivePolicy -RepoRoot $repoRoot).path
}
if (-not (Test-Path -LiteralPath $policyPath -PathType Leaf)) { throw "Prospective audit policy is missing: $policyPath" }
$policyJson = Get-Content -LiteralPath $policyPath -Raw | ConvertFrom-Json
$boundary = [string]$policyJson.prospective_boundary.last_pre_policy_session_id
if (-not $boundary) { throw "Prospective audit policy has no last_pre_policy_session_id: $policyPath" }
if (-not [bool]$policyJson.inclusion_rule.include_every_later_completed_audit) { throw "Prospective audit policy does not require chronological inclusion of every later audit." }
if ([bool]$policyJson.inclusion_rule.motion_or_activity_used_for_inclusion) { throw "Refusing policy that allows motion/activity-based audit inclusion." }
if ([bool]$policyJson.inclusion_rule.candidate_output_used_for_inclusion) { throw "Refusing policy that allows candidate-output-based audit inclusion." }

$frozenRoot = Resolve-RepoPath $FrozenDir
$mediaRoot = Resolve-RepoPath $Media
$reviewRootPath = Resolve-RepoPath $ReviewRoot
$assistModelPath = if ($ModelAssist) { Resolve-RepoPath $AssistModel } else { $null }
$productionConfigPath = Join-Path $repoRoot "config.json"
if (-not (Test-Path -LiteralPath $productionConfigPath -PathType Leaf)) {
    throw "Production config is missing: $productionConfigPath"
}
$productionConfig = Get-Content -LiteralPath $productionConfigPath -Raw -Encoding UTF8 | ConvertFrom-Json
if ([string]$productionConfig.model.topdown_pose_backend -ne "yolo_pose_frame") {
    throw "Prospective positive review requires the root-config production yolo_pose_frame backend."
}
$productionPoseModel = Resolve-RepoPath ([string]$productionConfig.model.topdown_pose_model)
if (-not (Test-Path -LiteralPath $productionPoseModel -PathType Leaf)) {
    throw "Production pose model is missing: $productionPoseModel"
}
$planArgs = @(
    "-m", $harnessModule,
    "audit-review-plan",
    "--frozen-dir", $frozenRoot,
    "--policy", $policyPath,
    "--batch-size", [string]$BatchSize
)
if ($SessionId) { $planArgs += @("--session-id", $SessionId) }
if ($UpgradeSessionId) { $planArgs += @("--upgrade-session-id", $UpgradeSessionId) }
if ($PositiveOnly) { $planArgs += "--positive-only" }
$plan = Invoke-JsonNative -Command $python -Arguments $planArgs -FailureMessage "Prospective audit review planning failed"
$recoverySelection = $plan.recovery_selection
$upgradeSelection = $plan.upgrade_selection
$upgrading = $null -ne $upgradeSelection
$recovering = $null -ne $recoverySelection
[string[]]$sessionIds = @(
    if ($upgrading) {
        $upgradeSelection.session_ids | ForEach-Object { [string]$_ }
    } elseif ($recovering) {
        $recoverySelection.session_ids | ForEach-Object { [string]$_ }
    } else {
        $plan.selected_session_ids | ForEach-Object { [string]$_ }
    }
)
$freshDisposition = if ($recovering -or $upgrading) { "" } else { [string]$plan.selected_disposition }
$captureContractFault = if ($upgrading) {
    $false
} elseif ($recovering) {
    -not [bool]$recoverySelection.capture_contract_compliant
} else {
    $freshDisposition -eq "capture_contract_acquisition_fault"
}
$timingPositiveSearch = if ($upgrading) {
    $false
} elseif ($recovering) {
    [bool]$recoverySelection.positive_discovery_allowed
} else {
    $freshDisposition -eq "timing_acquisition_fault"
}
$acquisitionQualificationOnly = $captureContractFault -or $timingPositiveSearch

if ($PlanOnly -or -not $sessionIds.Count) {
    $plannedSessionId = if ($sessionIds.Count) { [string]$sessionIds[0] } else { "" }
    $reviewCommand = if (-not $plannedSessionId) {
        $null
    } elseif ($upgrading) {
        ".\dev.ps1 validate pilot-passage prospective-review -UpgradeSessionId $plannedSessionId -LaunchPlayer"
    } elseif ($PositiveOnly) {
        ".\dev.ps1 validate pilot-passage prospective-review -SessionId $plannedSessionId -PositiveOnly -LaunchPlayer"
    } else {
        ".\dev.ps1 validate pilot-passage prospective-review -SessionId $plannedSessionId -LaunchPlayer"
    }
    [pscustomobject]@{
        mode = "prospective-audit-review"
        plan_only = [bool]$PlanOnly
        changed = $false
        recovered_existing_selection = $false
        exhaustive_upgrade = $upgrading
        policy = $policyPath
        prospective_boundary_session_id = $boundary
        selected_session_ids = $sessionIds
        plan = $plan
        selection = $null
        positive_mine = $null
        review = $null
        audit_qualification = $null
        review_assist = $null
        review_progress = $null
        review_player_command = $reviewCommand
        next_action = if ($null -eq $reviewCommand) {
            "No unresolved prospective audit is currently selected by this plan."
        } else {
            "Run $reviewCommand. During exhaustive playback, press E at entry start/end or X at exit start/end; U cancels/undoes."
        }
    } | ConvertTo-Json -Depth 10
    exit 0
}

$firstStamp = Get-SessionStamp $sessionIds[0]
$lastStamp = Get-SessionStamp $sessionIds[-1]
$selectionPath = if ($upgrading) {
    [System.IO.Path]::GetFullPath([string]$upgradeSelection.path)
} elseif ($recovering) {
    [System.IO.Path]::GetFullPath([string]$recoverySelection.path)
} else {
    Join-Path $frozenRoot "prospective_audit_review_${firstStamp}_${lastStamp}_v1.json"
}
$legacyReviewDir = Join-Path $reviewRootPath "prospective_audit_review_${firstStamp}_${lastStamp}_every_frame_v1"
$compactReviewDir = Join-Path $reviewRootPath "prospective_audit_review_${firstStamp}_${lastStamp}_every_frame_v2"
$legacyReviewIndex = Join-Path $legacyReviewDir "index.json"
$compactReviewIndex = Join-Path $compactReviewDir "index.json"
$reviewDir = if (Test-Path -LiteralPath $legacyReviewIndex -PathType Leaf) {
    $legacyReviewDir
} elseif (Test-Path -LiteralPath $compactReviewIndex -PathType Leaf) {
    $compactReviewDir
} elseif (Test-Path -LiteralPath $legacyReviewDir) {
    # Never silently bypass a partial legacy packet. Surface it for inspection.
    $legacyReviewDir
} elseif (Test-Path -LiteralPath $compactReviewDir) {
    $compactReviewDir
} else {
    # New review packets default to hash-bound synchronized pages because coding
    # agents can inspect local images directly but cannot see an OpenCV desktop
    # window through the tool boundary. Existing compact packets remain valid.
    $legacyReviewDir
}
$compactReview = $reviewDir -eq $compactReviewDir

if ($recovering -or $upgrading) {
    if (-not (Test-Path -LiteralPath $selectionPath -PathType Leaf)) {
        throw "Existing prospective selection is missing: $selectionPath"
    }
    $actualSelectionSha = (Get-FileHash -Algorithm SHA256 -LiteralPath $selectionPath).Hash.ToLowerInvariant()
    $expectedSelectionSha = if ($upgrading) { [string]$upgradeSelection.sha256 } else { [string]$recoverySelection.sha256 }
    if ($actualSelectionSha -ne $expectedSelectionSha.ToLowerInvariant()) {
        throw "Existing prospective selection hash changed: $selectionPath"
    }
    $selection = Get-Content -LiteralPath $selectionPath -Raw | ConvertFrom-Json
} else {
    if (Test-Path -LiteralPath $selectionPath) { throw "Refusing to rewrite existing frozen prospective review selection: $selectionPath" }
    $freezeArgs = @(
        "-m", $harnessModule,
        "freeze-media-selection",
        "--recording-root", $mediaRoot,
        "--output", $selectionPath,
        "--seed", "prospective-audit-review-${firstStamp}-${lastStamp}-v1",
        "--minimum-fps", "15",
        "--session-count", [string]$sessionIds.Count,
        "--audit-only"
    )
    foreach ($sessionId in $sessionIds) { $freezeArgs += @("--session-id", $sessionId) }
    if ($acquisitionQualificationOnly) { $freezeArgs += "--acquisition-qualification-only" }
    if ($timingPositiveSearch) { $freezeArgs += "--positive-discovery-allowed" }
    $selection = Invoke-JsonNative -Command $python -Arguments $freezeArgs -FailureMessage "Prospective audit review selection freeze failed"
}

# Every truth-capable or positive-salvage-capable audit gets the same cheap,
# candidate-blind doorway-motion locator immediately after its chronological
# selection is frozen. This is navigation only: it cannot establish absence,
# change cohort membership, or satisfy any truth-freeze requirement.
$positiveMine = $null
if (-not $captureContractFault -and -not $upgrading) {
    $positiveMineArgs = @{
        SelectionPath = $selectionPath
        SessionIds = $sessionIds
        FirstStamp = $firstStamp
        LastStamp = $lastStamp
    }
    if ($PositiveOnly -or $timingPositiveSearch) {
        $positiveMineArgs.PoseFallbackModel = $productionPoseModel
    }
    $positiveMine = Build-PositiveMine @positiveMineArgs
}

if ($captureContractFault) {
    if ($sessionIds.Count -ne 1) {
        throw "Pre-review acquisition faults must be dispositioned one session at a time."
    }
    $faultPath = Join-Path $frozenRoot "prospective_audit_review_${firstStamp}_${lastStamp}_acquisition_fault_v1.json"
    $qualificationCreated = $false
    if (Test-Path -LiteralPath $faultPath -PathType Leaf) {
        $auditQualification = Get-Content -LiteralPath $faultPath -Raw | ConvertFrom-Json
        if ([string]$auditQualification.selection.sha256 -ne (Get-FileHash -LiteralPath $selectionPath -Algorithm SHA256).Hash.ToLowerInvariant()) {
            throw "Existing capture-contract acquisition-fault artifact is bound to a different selection: $faultPath"
        }
    } else {
        $auditQualification = Invoke-JsonNative -Command $python -Arguments @(
            "-m", $harnessModule,
            "freeze-audit-fault",
            "--selection", $selectionPath,
            "--prospective-policy", $policyPath,
            "--output", $faultPath
        ) -FailureMessage "Prospective candidate-blind acquisition-fault freeze failed"
        $qualificationCreated = $true
    }
    [pscustomobject]@{
        mode = "prospective-audit-review"
        plan_only = $false
        changed = (-not $recovering) -or $qualificationCreated
        recovered_existing_selection = $recovering
        policy = $policyPath
        prospective_boundary_session_id = $boundary
        selected_session_ids = $sessionIds
        selection = $selection
        positive_mine = $null
        review = $null
        audit_qualification = $auditQualification
        review_assist = $null
        review_progress = $null
    } | ConvertTo-Json -Depth 12
    exit 0
}

# Source continuity is required for absence but not for visible positive truth.
# Preserve that distinction instead of discarding a naturally captured crossing
# merely because another interval in the same five-minute clip has a timing gap.
if ($timingPositiveSearch) {
    if ($sessionIds.Count -ne 1) {
        throw "Timing-disqualified positive-search audits must be handled one session at a time."
    }
    $faultPath = Join-Path $frozenRoot "prospective_audit_review_${firstStamp}_${lastStamp}_acquisition_fault_v1.json"
    $qualificationCreated = $false
    if (Test-Path -LiteralPath $faultPath -PathType Leaf) {
        $auditQualification = Get-Content -LiteralPath $faultPath -Raw | ConvertFrom-Json
        if ([string]$auditQualification.selection.sha256 -ne (Get-FileHash -LiteralPath $selectionPath -Algorithm SHA256).Hash.ToLowerInvariant()) {
            throw "Existing timing acquisition-fault artifact is bound to a different selection: $faultPath"
        }
    } else {
        $auditQualification = Invoke-JsonNative -Command $python -Arguments @(
            "-m", $harnessModule,
            "freeze-audit-fault",
            "--selection", $selectionPath,
            "--prospective-policy", $policyPath,
            "--output", $faultPath
        ) -FailureMessage "Prospective timing acquisition-fault freeze failed"
        $qualificationCreated = $true
    }
    $positiveSearch = Build-PositiveSearchPreparation -SelectionPath $selectionPath -FirstStamp $firstStamp -LastStamp $lastStamp
    [pscustomobject]@{
        mode = "prospective-audit-review"
        plan_only = $false
        changed = (-not $recovering) -or $qualificationCreated -or (-not [bool]$positiveMine.packet.reused) -or (-not [bool]$positiveSearch.packet.reused)
        recovered_existing_selection = $recovering
        policy = $policyPath
        prospective_boundary_session_id = $boundary
        selected_session_ids = $sessionIds
        selection = $selection
        positive_mine = $positiveMine
        review = $null
        audit_qualification = $auditQualification
        negative_capable = $false
        positive_search_required = $true
        positive_search_deferred = $false
        negative_incapable_basis = "source_timing_discontinuity"
        visual_scan = $null
        positive_search = $positiveSearch
        review_assist = $null
        review_progress = $null
    } | ConvertTo-Json -Depth 12
    exit 0
}

# A scout hit only needs enough candidate-blind evidence to confirm and freeze
# the visible positive. Do not render ~4,500 saved pairs merely to accumulate
# the fixed positive stopping count. The same immutable selection can be
# exhaustively upgraded later, before the cutoff is allowed to score.
if ($PositiveOnly) {
    if ($sessionIds.Count -ne 1 -or -not $SessionId) {
        throw "PositiveOnly review requires exactly one explicit scout-promoted session."
    }
    $positiveReviewDir = Join-Path $reviewRootPath "prospective_audit_review_${firstStamp}_${lastStamp}_positive_only_v1"
    New-Item -ItemType Directory -Force -Path $positiveReviewDir | Out-Null
    $annotationsPath = Join-Path $positiveReviewDir "annotations.json"
    $annotationsCreated = $false
    if (Test-Path -LiteralPath $annotationsPath -PathType Leaf) {
        $annotations = Get-Content -LiteralPath $annotationsPath -Raw | ConvertFrom-Json
        $selectionSha = (Get-FileHash -Algorithm SHA256 -LiteralPath $selectionPath).Hash.ToLowerInvariant()
        if ([string]$annotations.selection_sha256 -ne $selectionSha) {
            throw "Existing positive-only annotations are bound to a different selection: $annotationsPath"
        }
    } else {
        $annotations = Invoke-JsonNative -Command $python -Arguments @(
            "-m", $harnessModule,
            "truth-template",
            "--selection", $selectionPath,
            "--output", $annotationsPath
        ) -FailureMessage "Prospective positive-only truth template generation failed"
        $annotationsCreated = $true
    }
    $candidateWindowCount = [int]$positiveMine.packet.summary.candidate_window_count
    $visualReviewQueue = @()
    foreach ($packetSession in @($positiveMine.packet.sessions)) {
        $packetSessionId = [string]$packetSession.session_id
        foreach ($candidate in @($packetSession.candidates)) {
            $window = @($candidate.window_seconds)
            $candidateId = [string]$candidate.candidate_id
            $center = [double]$candidate.center_seconds
            $zoomDir = "output/passage_validation/agent_zoom/$packetSessionId/$candidateId"
            $visualReviewQueue += [pscustomobject]@{
                session_id = $packetSessionId
                candidate_id = $candidateId
                candidate_type = [string]$candidate.candidate_type
                direction_hint = [string]$candidate.direction_hint
                window_seconds = $window
                center_seconds = $center
                review_sheet_path = [string]$candidate.review_sheet.path
                review_sheet_sha256 = [string]$candidate.review_sheet.sha256
                agent_zoom_command = if ($window.Count -eq 2) {
                    ".\dev.ps1 validate video zoom --session output/automatic_recordings/$packetSessionId --start $([double]$window[0]) --end $([double]$window[1]) --center $center --frames 24 --focus-seconds 2 --output-dir $zoomDir"
                } else { $null }
                next_command_after_visual_confirmation = ".\dev.ps1 validate pilot-passage freeze-positive -SessionId $packetSessionId -Crossing <entry|exit>:<start_seconds>:<end_seconds> -ConfirmVisibleCrossing"
            }
        }
    }
    $positiveReviewPlayer = $null
    $positiveReviewIndex = Join-Path $positiveMine.output_dir "index.json"
    if ($LaunchPlayer -and $candidateWindowCount -gt 0) {
        $positiveReviewPlayer = Invoke-JsonNative -Command $python -Arguments @(
            "-m", $harnessModule,
            "positive-review-player",
            "--selection", $selectionPath,
            "--positive-review-index", $positiveReviewIndex,
            "--media", $mediaRoot,
            "--session-id", $SessionId
        ) -FailureMessage "Prospective exact-source positive review player failed"
    }
    [pscustomobject]@{
        mode = "prospective-audit-positive-review"
        plan_only = $false
        changed = (-not $recovering) -or $annotationsCreated -or (-not [bool]$positiveMine.packet.reused)
        recovered_existing_selection = $recovering
        exhaustive_upgrade = $false
        policy = $policyPath
        prospective_boundary_session_id = $boundary
        selected_session_ids = $sessionIds
        selection = $selection
        positive_mine = $positiveMine
        candidate_window_count = $candidateWindowCount
        visual_review_queue = $visualReviewQueue
        annotations = [pscustomobject]@{
            path = $annotationsPath
            selection_sha256 = [string]$annotations.selection_sha256
        }
        review = $positiveReviewPlayer
        review_player_command = if ($candidateWindowCount -gt 0) {
            ".\dev.ps1 validate pilot-passage prospective-review -SessionId $SessionId -PositiveOnly -LaunchPlayer"
        } else { $null }
        exhaustive_review_deferred = $true
        next_action = if ($candidateWindowCount -gt 0) {
            "Inspect visual_review_queue.review_sheet_path directly. If a candidate is ambiguous, run its agent_zoom_command. If synchronized A/B pixels confirm a crossing, run next_command_after_visual_confirmation with exact direction/start/end. -LaunchPlayer is an optional desktop fallback. Exhaustive review stays deferred until cutoff cleanup."
        } else {
            "No positive locator window survived exact selection. Do not freeze zero-crossing sampled truth; rerun prospective-review without -PositiveOnly to resolve this selected audit exhaustively."
        }
    } | ConvertTo-Json -Depth 12
    exit 0
}

# Check negative-capable saved signal before choosing the exhaustive visual-review path.
# IMPORTANT: failure here means only that crossing *absence* cannot be scored.
# The frozen prospective policy still permits a visible positive crossing from
# this media. Acquisition qualification is frozen independently of optional
# positive salvage, so a dark audit never blocks later chronological audits.
$faultPath = Join-Path $frozenRoot "prospective_audit_review_${firstStamp}_${lastStamp}_acquisition_fault_v1.json"
$visualQualification = $null
if (Test-Path -LiteralPath $faultPath -PathType Leaf) {
    $visualQualification = Get-Content -LiteralPath $faultPath -Raw | ConvertFrom-Json
    if ([string]$visualQualification.selection.sha256 -ne (Get-FileHash -LiteralPath $selectionPath -Algorithm SHA256).Hash.ToLowerInvariant()) {
        throw "Existing visual acquisition-fault artifact is bound to a different selection: $faultPath"
    }
} else {
    $visualQualification = Invoke-JsonNative -Command $python -Arguments @(
        "-m", $harnessModule,
        "qualify-audit-visual",
        "--selection", $selectionPath,
        "--media", $mediaRoot,
        "--output", $faultPath
    ) -FailureMessage "Prospective audit visual acquisition qualification failed"
}
if ([string]$visualQualification.qualification -eq "unscorable_acquisition_fault") {
    if ($upgrading) {
        [pscustomobject]@{
            mode = "prospective-audit-exhaustive-upgrade"
            plan_only = $false
            changed = [bool]$visualQualification.artifact_written
            recovered_existing_selection = $false
            exhaustive_upgrade = $true
            policy = $policyPath
            prospective_boundary_session_id = $boundary
            selected_session_ids = $sessionIds
            selection = $selection
            positive_mine = $null
            review = $null
            audit_qualification = $visualQualification
            negative_capable = $false
            exhaustive_upgrade_complete = $false
            next_action = "The prior visible positive remains frozen, but this session cannot support crossing absence and therefore cannot be exhaustively upgraded for the negative denominator."
        } | ConvertTo-Json -Depth 12
        exit 0
    }
    $positiveSearch = Build-PositiveSearchPreparation -SelectionPath $selectionPath -FirstStamp $firstStamp -LastStamp $lastStamp
    [pscustomobject]@{
        mode = "prospective-audit-review"
        plan_only = $false
        changed = (-not $recovering) -or [bool]$visualQualification.artifact_written
        recovered_existing_selection = $recovering
        policy = $policyPath
        prospective_boundary_session_id = $boundary
        selected_session_ids = $sessionIds
        selection = $selection
        positive_mine = $positiveMine
        review = $null
        audit_qualification = $visualQualification
        negative_capable = $false
        positive_search_required = $true
        positive_search_deferred = $false
        negative_incapable_basis = "saved_media_visual_observability"
        visual_scan = $visualQualification
        positive_search = $positiveSearch
        review_assist = $null
        review_progress = $null
    } | ConvertTo-Json -Depth 12
    exit 0
    }
$visualScan = $visualQualification
$visualSegments = @()
$unobservableVisualSegments = @()
if ($null -eq $visualQualification) {
    $visualScan = Invoke-JsonNative -Command $python -Arguments @(
        "-m", $harnessModule,
        "scan-audit-visual",
        "--selection", $selectionPath,
        "--media", $mediaRoot
    ) -FailureMessage "Prospective audit visual acquisition scan failed"
    $visualSegments = @($visualScan.segments)
    $unobservableVisualSegments = @(
        $visualSegments | Where-Object {
            -not [bool]$_.visual_observability.required_cameras_observable_for_absence
        }
    )
}
if ($visualSegments.Count -gt 0 -and $unobservableVisualSegments.Count -eq $visualSegments.Count) {
    if ($sessionIds.Count -ne 1) {
        throw "Negative-unscorable positive-search audits must be handled one session at a time."
    }
    $positiveSearch = Build-PositiveSearchPreparation -SelectionPath $selectionPath -FirstStamp $firstStamp -LastStamp $lastStamp
    $auditQualification = $visualQualification
    [pscustomobject]@{
        mode = "prospective-audit-review"
        plan_only = $false
        changed = (-not $recovering) -or (-not [bool]$positiveMine.packet.reused) -or (-not [bool]$positiveSearch.packet.reused)
        recovered_existing_selection = $recovering
        policy = $policyPath
        prospective_boundary_session_id = $boundary
        selected_session_ids = $sessionIds
        selection = $selection
        positive_mine = $positiveMine
        review = $null
        audit_qualification = $auditQualification
        negative_capable = $false
        positive_search_required = $true
        positive_search_deferred = $false
        negative_incapable_basis = "saved_media_visual_observability"
        visual_scan = $visualScan
        positive_search = $positiveSearch
        review_assist = $null
        review_progress = $null
    } | ConvertTo-Json -Depth 12
    exit 0
}
if ($unobservableVisualSegments.Count -gt 0) {
    $failedIds = @($unobservableVisualSegments | ForEach-Object { [string]$_.segment_id }) -join ', '
    throw "Mixed observable/unobservable prospective audit batch cannot be reviewed together; split the batch (failed: $failedIds)"
}

if ($ModelAssist -and -not (Test-Path -LiteralPath $assistModelPath -PathType Leaf)) {
    throw "Prospective review assist model is missing: $assistModelPath"
}

$reviewIndex = Join-Path $reviewDir "index.json"
$reviewProgressPath = Join-Path $reviewDir "review_progress.json"
$reviewCreated = $false
$reviewNeedsBuild = -not (Test-Path -LiteralPath $reviewIndex -PathType Leaf)
if (Test-Path -LiteralPath $reviewIndex -PathType Leaf) {
    $review = Invoke-JsonNative -Command $python -Arguments @(
        "-m", $harnessModule,
        "verify-exhaustive-review",
        "--selection", $selectionPath,
        "--review-index", $reviewIndex,
        "--media", $mediaRoot
    ) -FailureMessage "Existing prospective review packet verification failed"
    if (-not [bool]$review.visual_observability_complete) {
        $reviewedPageCount = 0
        if (Test-Path -LiteralPath $reviewProgressPath -PathType Leaf) {
            $existingProgress = Get-Content -LiteralPath $reviewProgressPath -Raw | ConvertFrom-Json
            $reviewedPageCount = [int]($existingProgress.reviewed_page_count)
        }
        if ($reviewedPageCount -gt 0) {
            throw "Existing review packet predates the visual-observability gate and already has $reviewedPageCount reviewed units; refusing automatic replacement: $reviewDir"
        }
        Remove-Item -LiteralPath $reviewDir -Recurse -Force
        $reviewNeedsBuild = $true
    }
}
if ($reviewNeedsBuild) {
    if (Test-Path -LiteralPath $reviewDir) {
        throw "Incomplete prospective review directory exists without index.json; inspect it before retrying: $reviewDir"
    }
    $tempReviewDir = "$reviewDir.tmp-$PID"
    if (Test-Path -LiteralPath $tempReviewDir) {
        throw "Temporary prospective review directory already exists: $tempReviewDir"
    }
    try {
        $reviewBuildArgs = @(
            "-m", $harnessModule,
            "exhaustive-review",
            "--selection", $selectionPath,
            "--media", $mediaRoot,
            "--output-dir", $tempReviewDir,
            "--every-frame",
            "--tiles-per-page", [string]$TilesPerPage,
            "--columns", [string]$Columns
        )
        if ($compactReview) {
            $reviewBuildArgs += "--compact-source"
        } else {
            $reviewBuildArgs += @("--published-output-dir", $reviewDir)
        }
        $review = Invoke-JsonNative -Command $python -Arguments $reviewBuildArgs -FailureMessage "Prospective every-frame review packet generation failed"
        Move-Item -LiteralPath $tempReviewDir -Destination $reviewDir
        $reviewCreated = $true
        $review = Invoke-JsonNative -Command $python -Arguments @(
            "-m", $harnessModule,
            "verify-exhaustive-review",
            "--selection", $selectionPath,
            "--review-index", $reviewIndex,
            "--media", $mediaRoot
        ) -FailureMessage "New prospective review packet verification failed"
    } catch {
        throw
    }
}

# Hash-bound synchronized pages are the normal agent review interface. The
# exact-source player remains an optional desktop adapter. Dense multi-page
# bundles are opt-in because downscaling several already-dense pages usually
# makes model-vision review worse, not faster.
$reviewBundles = $null
$reviewBundlesCreated = $false
if ($BuildBundles) {
    if ($compactReview) {
        throw "Review bundles require legacy rendered-page packets. Compact v2 uses the exact-source review player instead."
    }
    $reviewBundlesDir = Join-Path $reviewDir "review_bundles_${BundlePages}x${BundleColumns}"
    $reviewBundles = Invoke-JsonNative -Command $python -Arguments @(
        "-m", $harnessModule,
        "review-bundles",
        "--review-index", $reviewIndex,
        "--output-dir", $reviewBundlesDir,
        "--pages-per-bundle", [string]$BundlePages,
        "--columns", [string]$BundleColumns
    ) -FailureMessage "Prospective review convenience-bundle generation failed"
    $reviewBundlesCreated = -not [bool]$reviewBundles.reused
}

$reviewSegments = @($review.segments)
$unobservableSegments = @(
    $reviewSegments | Where-Object {
        -not [bool]$_.visual_observability.required_cameras_observable_for_absence
    }
)
$auditQualification = $null
$qualificationCreated = $false
if (
    [bool]$review.visual_observability_complete -and
    $reviewSegments.Count -gt 0 -and
    $unobservableSegments.Count -eq $reviewSegments.Count
) {
    if (Test-Path -LiteralPath $faultPath -PathType Leaf) {
        $auditQualification = Get-Content -LiteralPath $faultPath -Raw | ConvertFrom-Json
        if ([string]$auditQualification.selection.sha256 -ne (Get-FileHash -LiteralPath $selectionPath -Algorithm SHA256).Hash.ToLowerInvariant()) {
            throw "Existing acquisition-fault artifact is bound to a different selection: $faultPath"
        }
    } else {
        $auditQualification = Invoke-JsonNative -Command $python -Arguments @(
            "-m", $harnessModule,
            "freeze-audit-fault",
            "--selection", $selectionPath,
            "--review-index", $reviewIndex,
            "--media", $mediaRoot,
            "--output", $faultPath
        ) -FailureMessage "Prospective audit acquisition-fault freeze failed"
        $qualificationCreated = $true
    }
}

$reviewAssist = $null
$reviewProgress = $null
$reviewPlayer = $null
$agentReviewPlan = $null
$assistCreated = $false
if ($null -eq $auditQualification) {
    # Agent review is change-driven by default. Detector sampling stays sparse
    # while cheap pixel motion covers every saved pair, so stationary occupancy
    # collapses instead of forcing the agent through repetitive contact sheets.
    # This remains navigation assistance, never candidate output or truth.
    if ($ModelAssist) {
        $reviewAssistPath = Join-Path $reviewDir "assist.json"
        $reviewAssist = Invoke-JsonNative -Command $python -Arguments @(
            "-m", $harnessModule,
            "review-assist",
            "--selection", $selectionPath,
            "--review-index", $reviewIndex,
            "--media", $mediaRoot,
            "--output", $reviewAssistPath,
            "--model", $assistModelPath
        ) -FailureMessage "Prospective model-assisted review ranking failed"
        $assistCreated = -not [bool]$reviewAssist.reused
    }

    # Agent-first review surface. Critical changes stay direct/full-size,
    # ordinary activity is bundled moderately, and quiet spans are bundled
    # densely. Bundles never cross gaps, so an activity boundary is not hidden
    # inside a convenience mosaic. These surfaces must cover every authoritative
    # source page exactly once.
    if (
        -not $BuildBundles -and
        -not $compactReview -and
        $null -ne $reviewAssist
    ) {
        $quietRows = @($reviewAssist.pages | Where-Object { [string]$_.bucket -eq "quiet" })
        $motionCriticalThreshold = [double]$reviewAssist.parameters.motion_disagreement_threshold
        $boxCriticalThreshold = [math]::Max(0.20, 3.0 * [double]$reviewAssist.parameters.box_change_review_threshold)
        $criticalRows = @(
            $reviewAssist.pages | Where-Object {
                [string]$_.bucket -ne "quiet" -and (
                    [string]$_.bucket -eq "disagreement" -or
                    [double]$_.max_motion_score -ge $motionCriticalThreshold -or
                    [double]$_.max_person_box_change -ge $boxCriticalThreshold -or
                    [int]$_.presence_transition_count -ge 2
                )
            }
        )
        $criticalIds = @{}
        foreach ($row in $criticalRows) { $criticalIds[[string]$row.page_id] = $true }
        $activeRows = @(
            $reviewAssist.pages | Where-Object {
                [string]$_.bucket -ne "quiet" -and -not $criticalIds.ContainsKey([string]$_.page_id)
            }
        )
        $assistVersion = ([string]$reviewAssist.algorithm_version -replace '[^A-Za-z0-9_-]', '_')
        if (-not $assistVersion) { $assistVersion = "legacy" }
        $quietBundles = $null
        $activeBundles = $null
        $quietBundleRows = @()
        $activeBundleRows = @()
        if ($quietRows.Count) {
            $quietBundlePages = 6
            $quietBundleColumns = 2
            $quietBundlesDir = Join-Path $reviewDir "review_bundles_quiet_${quietBundlePages}x${quietBundleColumns}_${assistVersion}"
            $quietBundleArgs = @(
                "-m", $harnessModule,
                "review-bundles",
                "--review-index", $reviewIndex,
                "--output-dir", $quietBundlesDir,
                "--pages-per-bundle", [string]$quietBundlePages,
                "--columns", [string]$quietBundleColumns
            )
            foreach ($quietRow in $quietRows) {
                $quietBundleArgs += @("--include-page-id", [string]$quietRow.page_id)
            }
            $quietBundles = Invoke-JsonNative -Command $python -Arguments $quietBundleArgs -FailureMessage "Prospective quiet-page agent bundle generation failed"
            $reviewBundlesCreated = $reviewBundlesCreated -or (-not [bool]$quietBundles.reused)
            $quietBundleRows = @($quietBundles.segments | ForEach-Object { @($_.bundles) })
        }
        if ($activeRows.Count) {
            $activeBundlePages = 4
            $activeBundleColumns = 2
            $activeBundlesDir = Join-Path $reviewDir "review_bundles_active_${activeBundlePages}x${activeBundleColumns}_${assistVersion}"
            $activeBundleArgs = @(
                "-m", $harnessModule,
                "review-bundles",
                "--review-index", $reviewIndex,
                "--output-dir", $activeBundlesDir,
                "--pages-per-bundle", [string]$activeBundlePages,
                "--columns", [string]$activeBundleColumns
            )
            foreach ($activeRow in $activeRows) {
                $activeBundleArgs += @("--include-page-id", [string]$activeRow.page_id)
            }
            $activeBundles = Invoke-JsonNative -Command $python -Arguments $activeBundleArgs -FailureMessage "Prospective active-page agent bundle generation failed"
            $reviewBundlesCreated = $reviewBundlesCreated -or (-not [bool]$activeBundles.reused)
            $activeBundleRows = @($activeBundles.segments | ForEach-Object { @($_.bundles) })
        }
        $bundledQuietPageCount = if ($null -eq $quietBundles) { 0 } else { [int]$quietBundles.source_page_count }
        $bundledActivePageCount = if ($null -eq $activeBundles) { 0 } else { [int]$activeBundles.source_page_count }
        $coveredPageCount = $criticalRows.Count + $bundledActivePageCount + $bundledQuietPageCount
        if ($coveredPageCount -ne [int]$reviewAssist.summary.page_count) {
            throw "Agent review plan coverage mismatch: critical=$($criticalRows.Count) active_bundled=$bundledActivePageCount quiet_bundled=$bundledQuietPageCount total=$coveredPageCount expected=$($reviewAssist.summary.page_count)"
        }
        $agentReviewPlan = [pscustomobject]@{
            mode = "change_driven_agent_review_v2"
            authoritative_for_truth = $false
            critical_direct_units = @(
                $criticalRows | ForEach-Object {
                    [pscustomobject]@{
                        page_id = [string]$_.page_id
                        bucket = [string]$_.bucket
                        path = [string]$_.path
                        first_frame = [int]$_.first_frame
                        last_frame = [int]$_.last_frame
                    }
                }
            )
            active_bundles = @(
                $activeBundleRows | ForEach-Object {
                    [pscustomobject]@{
                        path = [string]$_.path
                        sha256 = [string]$_.sha256
                        source_page_ids = @($_.source_page_ids)
                        first_frame = [int]$_.first_frame
                        last_frame = [int]$_.last_frame
                    }
                }
            )
            quiet_bundles = @(
                $quietBundleRows | ForEach-Object {
                    [pscustomobject]@{
                        path = [string]$_.path
                        sha256 = [string]$_.sha256
                        source_page_ids = @($_.source_page_ids)
                        first_frame = [int]$_.first_frame
                        last_frame = [int]$_.last_frame
                    }
                }
            )
            critical_direct_page_count = $criticalRows.Count
            bundled_active_page_count = $bundledActivePageCount
            bundled_quiet_page_count = $bundledQuietPageCount
            active_bundle_count = $activeBundleRows.Count
            quiet_bundle_count = $quietBundleRows.Count
            critical_thresholds = [pscustomobject]@{
                motion_score = $motionCriticalThreshold
                person_box_change = $boxCriticalThreshold
                presence_transition_count = 2
            }
            source_page_count = [int]$reviewAssist.summary.page_count
            coverage_complete = $true
            guidance = "Inspect every critical_direct_unit full-size, every active_bundle at medium density, and every quiet_bundle at dense coverage. Bundles are disposable navigation only; mark authoritative source pages reviewed only after their pixels were actually checked. Use validate video zoom for ambiguity."
        }
        $reviewBundles = [pscustomobject]@{
            quiet = $quietBundles
            active = $activeBundles
        }
    }

    $reviewProgressArgs = @(
        "-m", $harnessModule,
        "review-progress",
        "--review-index", $reviewIndex,
        "--progress", $reviewProgressPath
    )
    foreach ($pageId in $ReviewedPageId) {
        $reviewProgressArgs += @("--mark", [string]$pageId)
    }
    $reviewProgress = Invoke-JsonNative -Command $python -Arguments $reviewProgressArgs -FailureMessage "Prospective review progress initialization failed"

    if ($LaunchPlayer) {
        $reviewPlayer = Invoke-JsonNative -Command $python -Arguments @(
            "-m", $harnessModule,
            "review-player",
            "--selection", $selectionPath,
            "--review-index", $reviewIndex,
            "--media", $mediaRoot,
            "--progress", $reviewProgressPath
        ) -FailureMessage "Prospective exact-source review player failed"
        $reviewProgress = Invoke-JsonNative -Command $python -Arguments @(
            "-m", $harnessModule,
            "review-progress",
            "--review-index", $reviewIndex,
            "--progress", $reviewProgressPath
        ) -FailureMessage "Prospective review progress refresh failed"
    }
}
$progressChanged = if ($null -eq $reviewProgress) { $false } else { [bool]$reviewProgress.changed }
$upgradeAnnotations = $null
$upgradeAnnotationsCreated = $false
$priorTruthPaths = @()
if ($upgrading -and $null -eq $auditQualification) {
    $priorTruthPaths = @(
        $upgradeSelection.truth_artifacts |
            ForEach-Object { [System.IO.Path]::GetFullPath([string]$_.path) }
    )
    if (-not $priorTruthPaths.Count) {
        throw "Exhaustive upgrade has no prior frozen truth artifacts to preserve."
    }
    $upgradeAnnotationsPath = Join-Path $reviewDir "upgrade_annotations.json"
    if (Test-Path -LiteralPath $upgradeAnnotationsPath -PathType Leaf) {
        $upgradeAnnotations = Get-Content -LiteralPath $upgradeAnnotationsPath -Raw | ConvertFrom-Json
        $selectionSha = (Get-FileHash -Algorithm SHA256 -LiteralPath $selectionPath).Hash.ToLowerInvariant()
        if ([string]$upgradeAnnotations.selection_sha256 -ne $selectionSha) {
            throw "Existing exhaustive-upgrade annotations are bound to a different selection: $upgradeAnnotationsPath"
        }
    } else {
        $upgradeArgs = @(
            "-m", $harnessModule,
            "truth-upgrade-template",
            "--selection", $selectionPath,
            "--output", $upgradeAnnotationsPath
        )
        foreach ($priorTruthPath in $priorTruthPaths) {
            $upgradeArgs += @("--prior-truth", $priorTruthPath)
        }
        $upgradeAnnotations = Invoke-JsonNative -Command $python -Arguments $upgradeArgs -FailureMessage "Prospective exhaustive-upgrade annotation preparation failed"
        $upgradeAnnotationsCreated = $true
    }
}
$selectionCreated = -not $recovering -and -not $upgrading
$changed = $selectionCreated -or $reviewCreated -or $reviewBundlesCreated -or $assistCreated -or $qualificationCreated -or $progressChanged -or $upgradeAnnotationsCreated
if ($null -ne $positiveMine) {
    $changed = $changed -or (-not [bool]$positiveMine.packet.reused)
}

$result = [pscustomobject]@{
    mode = if ($upgrading) { "prospective-audit-exhaustive-upgrade" } else { "prospective-audit-review" }
    plan_only = $false
    changed = $changed
    recovered_existing_selection = $recovering
    exhaustive_upgrade = $upgrading
    policy = $policyPath
    prospective_boundary_session_id = $boundary
    selected_session_ids = $sessionIds
    selection = $selection
    positive_mine = $positiveMine
    review = $review
    review_bundles = $reviewBundles
    agent_review_plan = $agentReviewPlan
    audit_qualification = $auditQualification
    review_assist = $reviewAssist
    review_progress = $reviewProgress
    next_visual_review_unit = if ($null -ne $reviewProgress) { $reviewProgress.next_review_unit } else { $null }
    mark_reviewed_page_command = if ($null -ne $auditQualification -or $null -eq $reviewProgress -or $null -eq $reviewProgress.next_review_unit) {
        $null
    } elseif ($upgrading) {
        ".\dev.ps1 validate pilot-passage prospective-review -UpgradeSessionId $($sessionIds[0]) -ReviewedPageId $([string]$reviewProgress.next_review_unit.page_id)"
    } else {
        ".\dev.ps1 validate pilot-passage prospective-review -SessionId $($sessionIds[0]) -ReviewedPageId $([string]$reviewProgress.next_review_unit.page_id)"
    }
    review_player = $reviewPlayer
    review_player_command = if ($null -eq $auditQualification) {
        if ($upgrading) {
            ".\dev.ps1 validate pilot-passage prospective-review -UpgradeSessionId $($sessionIds[0]) -LaunchPlayer"
        } else {
            ".\dev.ps1 validate pilot-passage prospective-review -SessionId $($sessionIds[0]) -LaunchPlayer"
        }
    } else { $null }
    finalize = if ($null -ne $auditQualification) { $null } else {
        [pscustomobject]@{
            no_crossings_command = if ($upgrading) { $null } else {
                ".\dev.ps1 validate pilot-passage freeze-exhaustive -SessionId $($sessionIds[0]) -ConfirmNoCrossings"
            }
            reviewed_every_frame_command = ".\dev.ps1 validate pilot-passage freeze-exhaustive -SessionId $($sessionIds[0]) -ConfirmReviewedEveryFrame"
            reviewed_every_frame_with_bookmarks_command = ".\dev.ps1 validate pilot-passage freeze-exhaustive -SessionId $($sessionIds[0]) -ConfirmReviewedEveryFrame -UseReviewBookmarks"
            crossing_argument = "Add -Crossing <entry|exit>:<start_seconds>:<end_seconds> for each crossing found in direct page review. -UseReviewBookmarks is only for crossings marked in the optional desktop player."
        }
    }
    next_action = if ($null -ne $auditQualification) {
        "Audit is acquisition-disqualified; follow the positive-salvage disposition instead of freezing negative truth."
    } elseif ($null -ne $reviewProgress.next_review_unit -and [string]$reviewProgress.next_review_unit.path) {
        "Inspect review_progress.next_review_unit.path directly and check every synchronized A/B tile. If ambiguous, use validate video zoom on that short source-time range. Then run mark_reviewed_page_command. Repeat until visual_review_complete=true; only then run the appropriate freeze-exhaustive command."
    } elseif ($null -ne $reviewProgress.next_review_unit) {
        "This existing compact review packet has no rendered page path. Use review_player_command as the desktop compatibility adapter, or regenerate only if the evidence contract permits replacing the unreviewed disposable packet."
    } elseif ($upgrading) {
        "Every required page is visually reviewed. Freeze the exhaustive upgrade with reviewed_every_frame_command plus -Crossing values for any newly discovered crossings, or use reviewed_every_frame_with_bookmarks_command only if desktop bookmarks were used."
    } else {
        "Every required page is visually reviewed. If no crossings were seen, run no_crossings_command. Otherwise run reviewed_every_frame_command with one -Crossing value per crossing. Use reviewed_every_frame_with_bookmarks_command only if desktop bookmarks were used."
    }
    upgrade_annotations = if ($null -eq $upgradeAnnotations) { $null } else {
        [pscustomobject]@{
            path = (Join-Path $reviewDir "upgrade_annotations.json")
            prior_truth_paths = $priorTruthPaths
            selection_sha256 = [string]$upgradeAnnotations.selection_sha256
            freeze_command = ".\dev.ps1 validate pilot-passage freeze-exhaustive -SessionId $($sessionIds[0]) -ConfirmReviewedEveryFrame"
        }
    }
}

if ($AgentSummary) {
    $compactPlan = if ($null -eq $agentReviewPlan) { $null } else {
        [pscustomobject]@{
            mode = [string]$agentReviewPlan.mode
            coverage_complete = [bool]$agentReviewPlan.coverage_complete
            source_page_count = [int]$agentReviewPlan.source_page_count
            critical_direct_page_count = [int]$agentReviewPlan.critical_direct_page_count
            active_bundle_count = [int]$agentReviewPlan.active_bundle_count
            quiet_bundle_count = [int]$agentReviewPlan.quiet_bundle_count
            critical_direct_paths = @($agentReviewPlan.critical_direct_units | ForEach-Object { [string]$_.path })
            active_bundle_paths = @($agentReviewPlan.active_bundles | ForEach-Object { [string]$_.path })
            quiet_bundle_paths = @($agentReviewPlan.quiet_bundles | ForEach-Object { [string]$_.path })
        }
    }
    [pscustomobject]@{
        schema_version = 1
        mode = [string]$result.mode
        changed = [bool]$result.changed
        exhaustive_upgrade = [bool]$result.exhaustive_upgrade
        selected_session_ids = @($result.selected_session_ids)
        acquisition_disqualified = ($null -ne $result.audit_qualification)
        agent_review_plan = $compactPlan
        review_progress = if ($null -eq $reviewProgress) { $null } else {
            [pscustomobject]@{
                review_unit_count = [int]$reviewProgress.review_unit_count
                reviewed_review_unit_count = [int]$reviewProgress.reviewed_review_unit_count
                pending_review_unit_count = [int]$reviewProgress.pending_review_unit_count
                visual_review_complete = [bool]$reviewProgress.visual_review_complete
                next_review_unit = $reviewProgress.next_review_unit
            }
        }
        mark_reviewed_page_command = $result.mark_reviewed_page_command
        finalize = $result.finalize
        upgrade_annotations = $result.upgrade_annotations
        next_action = [string]$result.next_action
    } | ConvertTo-Json -Depth 8
} else {
    $result | ConvertTo-Json -Depth 12
}
