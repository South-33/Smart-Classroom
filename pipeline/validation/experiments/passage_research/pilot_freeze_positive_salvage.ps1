<#
.SYNOPSIS
Finalize one negative-incapable prospective audit after full candidate-blind positive search.

.DESCRIPTION
This is the high-level terminal path for timing/signal acquisition faults whose
saved camera bytes can still establish visible positive crossings. It never
turns the fault into negative truth. The reviewer must explicitly attest that
the full positive-search playback was checked.

With -ConfirmNoVisibleCrossing, the audit closes as acquisition-only evidence.
With -ConfirmAllVisibleCrossingsFrozen, every visible crossing must already be
frozen or be supplied together through -Crossing. Candidate output remains
sealed throughout.
#>
param(
    [Parameter(Mandatory = $true)]
    [Alias("session-id")]
    [string]$SessionId,

    [string[]]$Crossing = @(),

    [Alias("confirm-no-visible-crossing")]
    [switch]$ConfirmNoVisibleCrossing,

    [Alias("confirm-all-visible-crossings-frozen")]
    [switch]$ConfirmAllVisibleCrossingsFrozen,

    [Alias("review-note")]
    [string]$ReviewNote = "full candidate-blind positive-search playback reviewed; visible crossing frozen",

    [Alias("reviewed-page-id")]
    [string[]]$ReviewedPageId = @(),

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
        throw "Cannot derive positive-salvage artifact name from session ID: $Value"
    }
    return "$($Matches[1])_$($Matches[2])"
}

if ($ConfirmNoVisibleCrossing -and $ConfirmAllVisibleCrossingsFrozen) {
    throw "Choose at most one terminal salvage outcome: -ConfirmNoVisibleCrossing or -ConfirmAllVisibleCrossingsFrozen."
}
$Crossing = @(
    foreach ($value in $Crossing) {
        foreach ($token in ([string]$value -split '\s+')) {
            if ($token) { $token }
        }
    }
)
$ReviewedPageId = @(
    $ReviewedPageId |
        ForEach-Object { @([string]$_ -split '[,\s]+') } |
        Where-Object { $_ }
)
$finalizing = [bool]($ConfirmNoVisibleCrossing -or $ConfirmAllVisibleCrossingsFrozen)
if (-not $finalizing -and $Crossing.Count) {
    throw "-Crossing is only valid when finalizing with -ConfirmAllVisibleCrossingsFrozen."
}
if ($ConfirmNoVisibleCrossing -and $Crossing.Count) {
    throw "-Crossing cannot be combined with -ConfirmNoVisibleCrossing."
}
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) { throw "Python virtual environment is missing: $python" }
foreach ($required in @($policyHelper, $closeScript)) {
    if (-not (Test-Path -LiteralPath $required -PathType Leaf)) { throw "Required prospective salvage helper is missing: $required" }
}

. $policyHelper
$policyPath = if ($Policy) { Resolve-RepoPath $Policy } else { [string](Get-PilotActiveProspectivePolicy -RepoRoot $repoRoot).path }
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
if ([int]$prospective.summary.chain_error_count -ne 0) { throw "Refusing positive salvage while the frozen evidence chain has errors." }
if ([int]$prospective.summary.candidate_score_artifact_count -ne 0) { throw "Refusing positive salvage after candidate score output has been opened." }

$candidates = @($prospective.positive_salvage_candidates | Where-Object { [string]$_.session_id -eq $SessionId })
if ($candidates.Count -ne 1) {
    throw "Session must resolve to exactly one unresolved positive-salvage candidate: $SessionId"
}
$candidate = $candidates[0]
$existingTruth = @(
    $prospective.audits |
        Where-Object { @($_.session_ids | ForEach-Object { [string]$_ }) -contains $SessionId } |
        ForEach-Object {
            $selectionRow = $_
            @($_.truth_artifacts) | Where-Object { [int]$_.truth_crossings -gt 0 } | ForEach-Object {
                [pscustomobject]@{ selection = $selectionRow; truth = $_ }
            }
        }
)

$selectionPath = $null
$truthPath = $null
$selectionPreparation = $null
if ([bool]$candidate.positive_truth_already_frozen) {
    if ($ConfirmNoVisibleCrossing) {
        throw "Visible positive truth is already frozen for this salvage session; only the positive completion outcome is valid."
    }
    if ($Crossing.Count) {
        throw "Do not add crossings after salvage positive truth is frozen. Review the full playback first and only complete if the existing truth already contains every visible crossing."
    }
    if ($existingTruth.Count -ne 1) {
        throw "Existing salvage positive truth must resolve to exactly one terminal artifact before completion."
    }
    $selectionPath = [System.IO.Path]::GetFullPath([string]$existingTruth[0].selection.path)
    $truthPath = [System.IO.Path]::GetFullPath([string]$existingTruth[0].truth.path)
}
else {
    if ($ConfirmAllVisibleCrossingsFrozen -and -not $Crossing.Count) {
        throw "Positive salvage completion requires every visible crossing in -Crossing when no positive truth is frozen yet."
    }
    if ($null -ne $candidate.positive_search_selection -and [string]$candidate.positive_search_selection.path) {
        $selectionPath = [System.IO.Path]::GetFullPath([string]$candidate.positive_search_selection.path)
    }
    else {
        $qualificationArtifacts = @($candidate.qualification_artifacts)
        if ($qualificationArtifacts.Count -ne 1) {
            throw "Positive salvage requires exactly one frozen acquisition-fault qualification artifact for safe derivation."
        }
        $sourceSelectionPath = [System.IO.Path]::GetFullPath([string]$candidate.source_selection.path)
        $qualificationPath = [System.IO.Path]::GetFullPath([string]$qualificationArtifacts[0].path)
        $selectionPath = Join-Path $frozenRoot "prospective_audit_review_${stamp}_${stamp}_positive_salvage_v1.json"
        $selectionPreparation = Invoke-JsonNative -Command $python -Arguments @(
            "-m", $harnessModule,
            "freeze-positive-salvage-selection",
            "--source-selection", $sourceSelectionPath,
            "--acquisition-fault", $qualificationPath,
            "--output", $selectionPath
        ) -FailureMessage "Positive-salvage selection freeze failed"
    }
}
if (-not (Test-Path -LiteralPath $selectionPath -PathType Leaf)) { throw "Positive-salvage selection is missing: $selectionPath" }

# Always bind the terminal attestation to a full-rate playback of the exact
# selection that carries the positive/no-positive claim. V2 also renders
# hash-bound contact sheets from that same decode pass so coding agents can
# review every saved A/B pair directly without depending on a desktop player.
$positiveSearchDir = Join-Path $reviewRootPath "prospective_audit_review_${stamp}_${stamp}_positive_salvage_search_v2"
$positiveSearch = Invoke-JsonNative -Command $python -Arguments @(
    "-m", $harnessModule,
    "positive-search",
    "--selection", $selectionPath,
    "--media", $mediaRoot,
    "--output-dir", $positiveSearchDir,
    "--agent-pages",
    "--tiles-per-page", "30",
    "--columns", "3"
) -FailureMessage "Full candidate-blind positive-salvage search preparation failed"
$positiveSearchIndex = Join-Path $positiveSearchDir "index.json"

# Positive-salvage media can never establish crossing absence, but the review
# obligation is still exhaustive for visible-positive discovery. Keep a
# disposable page checklist and a motion-only three-tier navigation surface.
# Motion affects presentation density only; every page remains required.
$reviewProgressPath = Join-Path $positiveSearchDir "review_progress.json"
$reviewProgressArgs = @(
    "-m", $harnessModule,
    "review-progress",
    "--review-index", $positiveSearchIndex,
    "--progress", $reviewProgressPath
)
foreach ($pageId in $ReviewedPageId) {
    $reviewProgressArgs += @("--mark", [string]$pageId)
}
$reviewProgress = Invoke-JsonNative -Command $python -Arguments $reviewProgressArgs -FailureMessage "Positive-salvage review progress update failed"

$pageRows = @()
foreach ($segment in @($positiveSearch.segments)) {
    $segmentId = [string]$segment.segment_id
    $pageNumber = 0
    foreach ($page in @($segment.pages)) {
        $pageNumber += 1
        $pageRows += [pscustomobject]@{
            page_id = "${segmentId}:page_$($pageNumber.ToString('000'))"
            segment_id = $segmentId
            page_number = $pageNumber
            path = [string]$page.path
            sha256 = [string]$page.sha256
            first_frame = [int]$page.first_frame
            last_frame = [int]$page.last_frame
            max_motion_score = [double]$page.max_motion_score
        }
    }
}
if (-not $pageRows.Count) {
    throw "Positive-salvage search did not produce agent review pages."
}

$criticalMotionThreshold = 0.08
$activeMotionThreshold = 0.04
$criticalRows = @($pageRows | Where-Object { [double]$_.max_motion_score -ge $criticalMotionThreshold })
$activeRows = @($pageRows | Where-Object {
    [double]$_.max_motion_score -ge $activeMotionThreshold -and
    [double]$_.max_motion_score -lt $criticalMotionThreshold
})
$quietRows = @($pageRows | Where-Object { [double]$_.max_motion_score -lt $activeMotionThreshold })

function Build-SalvageBundles {
    param(
        [Parameter(Mandatory = $true)][object[]]$Rows,
        [Parameter(Mandatory = $true)][string]$Name,
        [Parameter(Mandatory = $true)][int]$PagesPerBundle,
        [Parameter(Mandatory = $true)][int]$BundleColumns
    )
    if (-not $Rows.Count) { return $null }
    $bundleDir = Join-Path $positiveSearchDir $Name
    $args = @(
        "-m", $harnessModule,
        "review-bundles",
        "--review-index", $positiveSearchIndex,
        "--output-dir", $bundleDir,
        "--pages-per-bundle", [string]$PagesPerBundle,
        "--columns", [string]$BundleColumns
    )
    foreach ($row in $Rows) {
        $args += @("--include-page-id", [string]$row.page_id)
    }
    return Invoke-JsonNative -Command $python -Arguments $args -FailureMessage "Positive-salvage $Name generation failed"
}

$activeBundles = if ($activeRows.Count) {
    Build-SalvageBundles -Rows $activeRows -Name "review_bundles_active_4x2_motion_only_v1" -PagesPerBundle 4 -BundleColumns 2
} else { $null }
$quietBundles = if ($quietRows.Count) {
    Build-SalvageBundles -Rows $quietRows -Name "review_bundles_quiet_6x2_motion_only_v1" -PagesPerBundle 6 -BundleColumns 2
} else { $null }
$activeBundleRows = if ($null -eq $activeBundles) { @() } else { @($activeBundles.segments | ForEach-Object { @($_.bundles) }) }
$quietBundleRows = if ($null -eq $quietBundles) { @() } else { @($quietBundles.segments | ForEach-Object { @($_.bundles) }) }
$coveredPageCount = $criticalRows.Count + $(if ($null -eq $activeBundles) { 0 } else { [int]$activeBundles.source_page_count }) + $(if ($null -eq $quietBundles) { 0 } else { [int]$quietBundles.source_page_count })
if ($coveredPageCount -ne $pageRows.Count) {
    throw "Positive-salvage agent review coverage mismatch: covered=$coveredPageCount expected=$($pageRows.Count)"
}
$agentReviewPlan = [pscustomobject]@{
    mode = "positive_salvage_motion_agent_review_v1"
    authoritative_for_crossing_absence = $false
    critical_direct_units = @($criticalRows)
    active_bundles = @($activeBundleRows)
    quiet_bundles = @($quietBundleRows)
    critical_direct_page_count = $criticalRows.Count
    bundled_active_page_count = if ($null -eq $activeBundles) { 0 } else { [int]$activeBundles.source_page_count }
    bundled_quiet_page_count = if ($null -eq $quietBundles) { 0 } else { [int]$quietBundles.source_page_count }
    active_bundle_count = $activeBundleRows.Count
    quiet_bundle_count = $quietBundleRows.Count
    motion_thresholds = [pscustomobject]@{
        critical = $criticalMotionThreshold
        active = $activeMotionThreshold
    }
    source_page_count = $pageRows.Count
    coverage_complete = $true
    guidance = "Inspect every critical page full-size, every active bundle at medium density, and every quiet bundle at dense coverage. Motion is navigation only. Every source page must be visually reviewed; no-crossing completion closes salvage debt only and never creates negative truth."
}

$negativeFinalizeCommand = ".\dev.ps1 validate pilot-passage freeze-salvage -SessionId $SessionId -ConfirmNoVisibleCrossing"
$positiveFinalizeCommand = if ([bool]$candidate.positive_truth_already_frozen) {
    ".\dev.ps1 validate pilot-passage freeze-salvage -SessionId $SessionId -ConfirmAllVisibleCrossingsFrozen"
}
else {
    ".\dev.ps1 validate pilot-passage freeze-salvage -SessionId $SessionId -Crossing <entry|exit>:<start_seconds>:<end_seconds> -ConfirmAllVisibleCrossingsFrozen"
}

# Confirmation is intentionally a second transaction. A first run may prepare
# the immutable selection/playback, but it cannot consume an attestation for a
# packet that did not exist before that invocation.
if (-not $finalizing -or -not [bool]$positiveSearch.reused) {
    [pscustomobject]@{
        schema_version = 1
        mode = "pilot-passage-positive-salvage-review"
        session_id = $SessionId
        finalized = $false
        packet_preexisted_this_invocation = [bool]$positiveSearch.reused
        selection = [pscustomobject]@{ path = $selectionPath; preparation = $selectionPreparation }
        positive_search = [pscustomobject]@{
            path = $positiveSearchIndex
            output_dir = $positiveSearchDir
            reused = [bool]$positiveSearch.reused
            authoritative_for_crossing_absence = $false
        }
        agent_review_plan = $agentReviewPlan
        review_progress = $reviewProgress
        positive_truth_already_frozen = [bool]$candidate.positive_truth_already_frozen
        mark_reviewed_page_command = if ($null -ne $reviewProgress.next_review_unit) {
            ".\dev.ps1 validate pilot-passage freeze-salvage -SessionId $SessionId -ReviewedPageId $([string]$reviewProgress.next_review_unit.page_id)"
        } else { $null }
        next_action = "Review the entire candidate-blind full-rate positive-search packet. Agent pages and playback cover the same saved pairs. Then rerun exactly one terminal outcome. Do not infer crossing absence from scout or motion tiers."
        finalize_no_visible_crossing = $negativeFinalizeCommand
        finalize_all_visible_crossings = $positiveFinalizeCommand
    } | ConvertTo-Json -Depth 12
    exit 0
}

$truth = $null
if ($ConfirmAllVisibleCrossingsFrozen -and $null -eq $truthPath) {
    $annotationDir = Join-Path $reviewRootPath "prospective_audit_review_${stamp}_${stamp}_positive_salvage_v1"
    New-Item -ItemType Directory -Force -Path $annotationDir | Out-Null
    $annotationsPath = Join-Path $annotationDir "annotations.json"
    if (-not (Test-Path -LiteralPath $annotationsPath -PathType Leaf)) {
        [void](Invoke-JsonNative -Command $python -Arguments @(
            "-m", $harnessModule,
            "truth-template",
            "--selection", $selectionPath,
            "--output", $annotationsPath
        ) -FailureMessage "Positive-salvage truth template creation failed")
    }
    $truthPath = Join-Path $frozenRoot "prospective_audit_review_${stamp}_${stamp}_positive_salvage_truth_v1.json"
    $freezeArgs = @(
        "-m", $harnessModule,
        "freeze-confirmed-positive-truth",
        "--selection", $selectionPath,
        "--annotations", $annotationsPath,
        "--output", $truthPath,
        "--session-id", $SessionId,
        "--review-note", $ReviewNote,
        "--confirm-visible-crossing"
    )
    foreach ($value in $Crossing) {
        $parts = @($value.Split(':'))
        if ($parts.Count -ne 3 -or $parts[0] -notin @("entry", "exit")) {
            throw "Invalid -Crossing '$value'. Use entry:start_seconds:end_seconds or exit:start_seconds:end_seconds."
        }
        $freezeArgs += @("--crossing", $parts[0], $parts[1], $parts[2])
    }
    $truth = Invoke-JsonNative -Command $python -Arguments $freezeArgs -FailureMessage "Positive-salvage truth freeze failed"
}

$completionPath = Join-Path $frozenRoot "prospective_audit_review_${stamp}_${stamp}_positive_salvage_complete_v1.json"
$completionArgs = @(
    "-m", $harnessModule,
    "freeze-positive-search-fault",
    "--selection", $selectionPath,
    "--positive-search-index", $positiveSearchIndex,
    "--media", $mediaRoot,
    "--output", $completionPath
)
if ($ConfirmNoVisibleCrossing) {
    $completionArgs += "--confirm-no-visible-crossing"
}
else {
    $completionArgs += @(
        "--visible-positive-truth", $truthPath,
        "--confirm-all-visible-crossings-frozen"
    )
}
$completion = Invoke-JsonNative -Command $python -Arguments $completionArgs -FailureMessage "Positive-salvage terminal completion freeze failed"

$prospectiveAfter = Invoke-JsonNative -Command $python -Arguments @(
    "-m", $harnessModule,
    "prospective-audit-status",
    "--frozen-dir", $frozenRoot,
    "--policy", $policyPath
) -FailureMessage "Post-salvage prospective status failed"
$autoPause = $null
if (-not $NoAutoPause -and [bool]$prospectiveAfter.summary.truth_target_reached -and $null -eq $prospectiveAfter.collection_closure) {
    $autoPause = Invoke-JsonNative -Command "powershell" -Arguments @(
        "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $closeScript
    ) -FailureMessage "Automatic truth-target close after positive salvage failed"
}

[pscustomobject]@{
    schema_version = 1
    mode = "pilot-passage-freeze-positive-salvage"
    session_id = $SessionId
    selection = [pscustomobject]@{ path = $selectionPath; preparation = $selectionPreparation }
    positive_search = [pscustomobject]@{ path = $positiveSearchIndex; reused = [bool]$positiveSearch.reused }
    truth = if ($null -ne $truthPath) { [pscustomobject]@{ path = $truthPath; crossings = if ($null -ne $truth) { [int]$truth.summary.truth_crossings } else { $null } } } else { $null }
    completion = [pscustomobject]@{
        path = $completionPath
        visible_crossing_found = [bool]$completion.positive_search.visible_crossing_found
        visible_positive_crossing_count = [int]$completion.summary.visible_positive_crossing_count
    }
    prospective = [pscustomobject]@{
        frozen_truth_crossings = [int]$prospectiveAfter.summary.frozen_truth_crossings
        truth_crossing_target = [int]$prospectiveAfter.summary.truth_crossing_target
        truth_target_reached = [bool]$prospectiveAfter.summary.truth_target_reached
        truth_cutoff_chronology_complete = [bool]$prospectiveAfter.summary.truth_cutoff_chronology_complete
        remaining_positive_salvage_candidates = [int]$prospectiveAfter.summary.positive_salvage_candidate_session_count
    }
    auto_pause = $autoPause
    next_action = if ($null -ne $autoPause) { [string]$autoPause.next_action } elseif ([bool]$prospectiveAfter.summary.truth_target_reached) { ".\dev.ps1 validate pilot-passage close-at-truth-target" } else { ".\dev.ps1 validate pilot-passage cycle" }
} | ConvertTo-Json -Depth 16
