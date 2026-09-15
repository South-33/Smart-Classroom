<#
.SYNOPSIS
Read-only bird's-eye status for the active pilot passage evidence program.

.DESCRIPTION
Resolves and hash-verifies the active prospective policy, checks the live
recorder policy and privacy-safe passage runtime binding, performs
candidate-blind remote audit discovery, compares completed audits with frozen
evidence, summarizes the active prospective cohort, and reports the current
candidate-transfer and scheduler qualifications.

This command never fetches media, opens candidate output, freezes evidence, or
changes recorder/runtime state. It is the operator-facing source for dynamic
cohort counts that should not be copied into the runbook.
#>
param(
    [switch]$Compact
)

$ErrorActionPreference = "Stop"

$repoRoot = Resolve-Path (Join-Path $PSScriptRoot "..\..\..\..")
$python = Join-Path $repoRoot ".venv\Scripts\python.exe"
$transferScript = Join-Path $PSScriptRoot "pilot_recording_transfer.ps1"
$policyHelper = Join-Path $PSScriptRoot "pilot_policy.ps1"
$frozenDir = Join-Path $PSScriptRoot "frozen"
$harnessModule = "pipeline.validation.experiments.passage_research.pilot_auto_passage_harness"
$schedulerQualificationPath = Join-Path $frozenDir "v30_endpoint_demand_personvit_schedule_jetson_qualification_v1.json"
$candidateTransferPath = Join-Path $frozenDir "candidate_v32_transfer_verdict_v1.json"
$successorRejectionPath = Join-Path $frozenDir "destination_border_clearance_v1_production_rejection_without_scoring_v1.json"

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

if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    throw "Python virtual environment is missing: $python"
}
if (-not (Test-Path -LiteralPath $transferScript -PathType Leaf)) {
    throw "Pilot recording transfer helper is missing: $transferScript"
}
if (-not (Test-Path -LiteralPath $policyHelper -PathType Leaf)) {
    throw "Pilot policy helper is missing: $policyHelper"
}

. $policyHelper
$activePolicy = Get-PilotActiveProspectivePolicy -RepoRoot $repoRoot
$policyPath = [string]$activePolicy.path
$policyJson = Get-Content -LiteralPath $policyPath -Raw -Encoding UTF8 | ConvertFrom-Json
$productionConfigPath = Join-Path $repoRoot "config.json"
if (-not (Test-Path -LiteralPath $productionConfigPath -PathType Leaf)) {
    throw "Production config is missing: $productionConfigPath"
}
$productionConfig = Get-Content -LiteralPath $productionConfigPath -Raw -Encoding UTF8 | ConvertFrom-Json
$productionPassageEnabled = [bool]$productionConfig.passage.enabled
$successorRejection = $null
if (Test-Path -LiteralPath $successorRejectionPath -PathType Leaf) {
    $successorRejection = Get-Content -LiteralPath $successorRejectionPath -Raw -Encoding UTF8 | ConvertFrom-Json
    if (
        [string]$successorRejection.mode -ne "successor_production_rejection_without_scoring" -or
        [string]$successorRejection.decision -ne "rejected_for_production_qualification_without_scoring" -or
        [bool]$successorRejection.candidate_output_generated_or_opened -or
        [bool]$successorRejection.candidate_output_consulted
    ) {
        throw "Frozen successor rejection receipt is malformed or does not preserve the blind boundary: $successorRejectionPath"
    }
}
$successorRejectedWithoutScoring = $null -ne $successorRejection

$livePolicy = Invoke-JsonNative -Command "powershell" -Arguments @(
    "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $transferScript,
    "policy-status", "-Policy", $policyPath
) -FailureMessage "Pilot passage live policy status failed"

$runtimeStatus = Invoke-JsonNative -Command "powershell" -Arguments @(
    "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $transferScript,
    "runtime-status"
) -FailureMessage "Pilot passage live runtime-boundary status failed"

$opportunitySnapshot = Invoke-JsonNative -Command "powershell" -Arguments @(
    "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $transferScript,
    "opportunities"
) -FailureMessage "Pilot passage opportunity snapshot failed"

$inbox = Invoke-JsonNative -Command "powershell" -Arguments @(
    "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $transferScript,
    "inbox"
) -FailureMessage "Pilot passage audit inbox failed"

$tempRoot = Join-Path ([System.IO.Path]::GetTempPath()) "smartcampus-pilot-status-$PID-$([guid]::NewGuid().ToString('N'))"
New-Item -ItemType Directory -Force -Path $tempRoot | Out-Null
try {
    $inboxPath = Join-Path $tempRoot "inbox.json"
    $inbox | ConvertTo-Json -Depth 10 | Set-Content -LiteralPath $inboxPath -Encoding UTF8
    $opportunityPath = Join-Path $tempRoot "opportunities.json"
    $opportunitySnapshot | ConvertTo-Json -Depth 12 | Set-Content -LiteralPath $opportunityPath -Encoding UTF8

    $opportunityStatus = Invoke-JsonNative -Command $python -Arguments @(
        "-m", $harnessModule,
        "audit-opportunity-status",
        "--snapshot", $opportunityPath,
        "--policy", $policyPath
    ) -FailureMessage "Pilot passage opportunity verification failed"

    $preservation = Invoke-JsonNative -Command $python -Arguments @(
        "-m", $harnessModule,
        "audit-preservation-plan",
        "--inbox", $inboxPath,
        "--frozen-dir", $frozenDir
    ) -FailureMessage "Pilot passage preservation planning failed"

    $prospective = Invoke-JsonNative -Command $python -Arguments @(
        "-m", $harnessModule,
        "prospective-audit-status",
        "--frozen-dir", $frozenDir,
        "--policy", $policyPath
    ) -FailureMessage "Pilot passage prospective status failed"

    $idleCleanup = Invoke-JsonNative -Command $python -Arguments @(
        "-m", $harnessModule,
        "prospective-idle-cleanup-plan",
        "--frozen-dir", $frozenDir,
        "--policy", $policyPath
    ) -FailureMessage "Pilot passage idle cleanup planning failed"

    $acceptanceStatus = Invoke-JsonNative -Command $python -Arguments @(
        "-m", $harnessModule,
        "prospective-acceptance-status",
        "--frozen-dir", $frozenDir,
        "--policy", $policyPath
    ) -FailureMessage "Pilot passage prospective acceptance status failed"

    $storageObservation = Invoke-JsonNative -Command $python -Arguments @(
        "-m", $harnessModule,
        "audit-storage-observation",
        "--frozen-dir", $frozenDir,
        "--recent-limit", "12"
    ) -FailureMessage "Pilot passage audit storage observation failed"

    $policyCapacity = Invoke-JsonNative -Command $python -Arguments @(
        "-m", $harnessModule,
        "audit-policy-capacity",
        "--duration-seconds", ([string]$livePolicy.policy.expected_duration_seconds),
        "--interval-seconds", ([string]$livePolicy.policy.expected_interval_seconds),
        "--jitter-seconds", ([string]$livePolicy.policy.expected_jitter_seconds),
        "--frozen-dir", $frozenDir,
        "--recent-storage-limit", "12"
    ) -FailureMessage "Pilot passage audit capacity projection failed"

    $scheduleIntervalSeconds = [double]$livePolicy.live.interval_seconds
    $nextAuditDeadline = $livePolicy.live.next_validation_audit_seconds
    if ($scheduleIntervalSeconds -eq 0.0 -or $null -eq $nextAuditDeadline) {
        $scheduleProjection = [pscustomobject]@{
            schema_version = 1
            purpose = "read-only projection of the next predeclared in-scope validation-audit deadline"
            state = if ($scheduleIntervalSeconds -eq 0.0) { "paused" } else { "unavailable_missing_deadline" }
            exact_under_current_phase = $false
            candidate_output_consulted = $false
            changes_frozen_schedule = $false
            observed_at_utc = [string]$livePolicy.live.observed_at_utc
            next_raw_deadline_seconds_from_observation = $null
            projected_start_utc = $null
            projected_end_utc = $null
            projected_start_local = $null
            projected_end_local = $null
            seconds_from_observation_to_start = $null
            seconds_until_start_at_snapshot = $null
            phase_assumption = if ($scheduleIntervalSeconds -eq 0.0) {
                "validation-audit scheduling is durably paused; a new prospective policy must explicitly resume collection"
            }
            else {
                "recorder reported no next validation-audit deadline; next-window readiness fails closed until the schedule is repaired"
            }
        }
    }
    else {
        $scheduleProjectionArgs = @(
            "-m", $harnessModule,
            "audit-schedule-projection",
            "--observed-at-utc", ([string]$livePolicy.live.observed_at_utc),
            "--next-deadline-seconds", ([string]$nextAuditDeadline),
            "--interval-seconds", ([string]$scheduleIntervalSeconds),
            "--duration-seconds", ([string]$livePolicy.live.duration_seconds),
            "--jitter-seconds", ([string]$livePolicy.live.jitter_seconds),
            "--local-utc-offset-minutes", ([string]$livePolicy.live.local_utc_offset_minutes)
        )
        foreach ($weekday in @($livePolicy.live.iso_weekdays)) {
            $scheduleProjectionArgs += @("--iso-weekday", ([string]$weekday))
        }
        foreach ($window in @($livePolicy.live.local_time_windows)) {
            $scheduleProjectionArgs += @("--local-time-window", ([string]$window))
        }
        $scheduleProjection = Invoke-JsonNative -Command $python -Arguments $scheduleProjectionArgs -FailureMessage "Pilot passage next-window schedule projection failed"
    }
}
finally {
    Remove-Item -LiteralPath $tempRoot -Recurse -Force -ErrorAction SilentlyContinue
}

$schedulerQualification = $null
if (Test-Path -LiteralPath $schedulerQualificationPath -PathType Leaf) {
    try {
        $qualification = Get-Content -LiteralPath $schedulerQualificationPath -Raw -Encoding UTF8 | ConvertFrom-Json
        $schedulerQualification = [pscustomobject]@{
            path = $schedulerQualificationPath
            sha256 = (Get-FileHash -LiteralPath $schedulerQualificationPath -Algorithm SHA256).Hash.ToLowerInvariant()
            qualification_id = [string]$qualification.qualification_id
            decision = [string]$qualification.decision
            production_deploy_allowed = [bool]$qualification.production_deploy_allowed
            modeled_crop_embed_wall_reduction_fraction = [double]$qualification.hardware_weighted_replay.crop_plus_embed_wall_mean_ms.reduction_fraction
            integrated_live_runtime_still_required = [bool]$qualification.implementation_binding.integrated_live_runtime_still_required
            blocker = [string]$qualification.production_deploy_blocker
        }
    }
    catch {
        throw "Frozen scheduler qualification is unreadable: $schedulerQualificationPath ($($_.Exception.Message))"
    }
}

$candidateTransfer = $null
if (Test-Path -LiteralPath $candidateTransferPath -PathType Leaf) {
    try {
        $transfer = Get-Content -LiteralPath $candidateTransferPath -Raw -Encoding UTF8 | ConvertFrom-Json
        $candidateTransfer = [pscustomobject]@{
            path = $candidateTransferPath
            sha256 = (Get-FileHash -LiteralPath $candidateTransferPath -Algorithm SHA256).Hash.ToLowerInvariant()
            verdict_id = [string]$transfer.verdict_id
            candidate_id = [string]$transfer.candidate.candidate_id
            decision = [string]$transfer.decision
            candidate_tuned_after_transfer = [bool]$transfer.candidate_tuned_after_transfer
            production_acceptance = [bool]$transfer.production_acceptance
            prospective_acceptance_required = [bool]$transfer.prospective_acceptance_required
        }
    }
    catch {
        throw "Frozen V32 transfer verdict is unreadable: $candidateTransferPath ($($_.Exception.Message))"
    }
}

$prospectiveSummary = $prospective.summary
$preservationSummary = $preservation.summary
$inboxSummary = $inbox.summary
$chainHealthy = ([int]$prospectiveSummary.chain_error_count -eq 0)
$remoteClosedCovered = ([int]$preservationSummary.new_session_count -eq 0)
$liveAuditIdle = -not [bool]$livePolicy.live.validation_audit_active
$latestCompletedSessionId = [string](
    $inbox.sessions |
        Where-Object { [bool]$_.completed_for_disposition } |
        Sort-Object session_id |
        Select-Object -Last 1 -ExpandProperty session_id
)
$collectionClosure = $prospective.collection_closure
$closureLastSessionId = if ($null -ne $collectionClosure) {
    [string]$collectionClosure.last_included_session_id
}
else {
    ""
}
$closureQualificationEligible = if (
    $null -ne $collectionClosure -and
    $null -ne $collectionClosure.PSObject.Properties["qualification_eligible"]
) {
    [bool]$collectionClosure.qualification_eligible
}
else {
    $true
}
$closureQualificationIneligibilityReason = if (
    $null -ne $collectionClosure -and
    $null -ne $collectionClosure.PSObject.Properties["qualification_ineligibility_reason"]
) {
    [string]$collectionClosure.qualification_ineligibility_reason
}
else {
    ""
}
$liveCollectionPaused = (
    [double]$livePolicy.live.interval_seconds -eq 0.0 -and
    -not [bool]$livePolicy.live.validation_audit_active -and
    [bool]$livePolicy.live.schedule_persisted
)
$truthTargetReachedForCollection = (
    $null -ne $prospectiveSummary.PSObject.Properties["truth_target_reached"] -and
    [bool]$prospectiveSummary.truth_target_reached
)
$candidateScoreArtifactCountForCollection = if (
    $null -ne $prospectiveSummary.PSObject.Properties["candidate_score_artifact_count"]
) {
    [int]$prospectiveSummary.candidate_score_artifact_count
}
else {
    0
}
$truthTargetPauseHealthy = (
    $liveCollectionPaused -and
    $null -eq $collectionClosure -and
    $truthTargetReachedForCollection -and
    $candidateScoreArtifactCountForCollection -eq 0 -and
    $chainHealthy -and
    $remoteClosedCovered
)
$closureMatchesLatestCompleted = (
    $null -ne $collectionClosure -and
    $closureLastSessionId -and
    $closureLastSessionId -eq $latestCompletedSessionId
)
$truthTargetClosureExpected = (
    $null -ne $prospectiveSummary.PSObject.Properties["truth_target_reached"] -and
    [bool]$prospectiveSummary.truth_target_reached -and
    [string]$prospectiveSummary.truth_cutoff_session_id
)
$closureMatchesDeclaredBoundary = if ($truthTargetClosureExpected) {
    $null -ne $collectionClosure -and
    $closureLastSessionId -eq [string]$prospectiveSummary.truth_cutoff_session_id
}
else {
    $closureMatchesLatestCompleted
}
$closedCohortPauseHealthy = (
    $liveCollectionPaused -and
    $closureMatchesDeclaredBoundary -and
    $closureQualificationEligible -and
    [bool]$collectionClosure.resume_requires_new_prospective_policy -and
    $chainHealthy -and
    $remoteClosedCovered
)
$retiredCohortPauseHealthy = (
    $liveCollectionPaused -and
    $closureMatchesLatestCompleted -and
    -not $closureQualificationEligible -and
    [bool]$collectionClosure.resume_requires_new_prospective_policy -and
    $chainHealthy -and
    $remoteClosedCovered
)
$collectionStateHealthy = (
    [bool]$livePolicy.conformant -or
    $truthTargetPauseHealthy -or
    $closedCohortPauseHealthy -or
    $retiredCohortPauseHealthy
)
$collectionState = if ($retiredCohortPauseHealthy) {
    "paused_retired_cohort"
}
elseif ($closedCohortPauseHealthy) {
    "paused_closed_cohort"
}
elseif ($truthTargetPauseHealthy) {
    "paused_truth_target"
}
elseif ([bool]$livePolicy.conformant) {
    "scheduled_open_cohort"
}
elseif ($liveCollectionPaused) {
    "unexpected_pause"
}
else {
    "unexpected_policy_drift"
}
$allClockEquivalentGibPerDay = [double]$policyCapacity.storage_estimate.nominal_media_gib_per_day
$allClockEquivalentReviewPagesPerDay = [double]$policyCapacity.review.nominal_pages_per_day
$scopeWeekdays = @()
$scopeWindows = @()
$scopeHoursPerWeek = 168.0
$scopeHoursPerActiveWeekday = 24.0
$scopeFractionOfWallClock = 1.0
$isLocalClockScoped = (
    $null -ne $policyJson.PSObject.Properties["population_scope"] -and
    $null -ne $policyJson.population_scope -and
    [string]$policyJson.population_scope.type -eq "predeclared_local_clock_stratum"
)
if ($isLocalClockScoped) {
    $scopeWeekdays = @($policyJson.population_scope.iso_weekdays | ForEach-Object { [int]$_ } | Sort-Object -Unique)
    $scopeWindows = @($policyJson.population_scope.local_time_windows | ForEach-Object { [string]$_ })
    $dailyScopeHours = 0.0
    foreach ($window in $scopeWindows) {
        $bounds = $window.Split("-")
        if ($bounds.Count -ne 2) { throw "Active policy has invalid local-time window: $window" }
        $startParts = $bounds[0].Split(":")
        $endParts = $bounds[1].Split(":")
        if ($startParts.Count -ne 2 -or $endParts.Count -ne 2) { throw "Active policy has invalid local-time window: $window" }
        $startMinutes = 60 * [int]$startParts[0] + [int]$startParts[1]
        $endMinutes = 60 * [int]$endParts[0] + [int]$endParts[1]
        if ($endMinutes -le $startMinutes) { throw "Active policy has non-positive local-time window: $window" }
        $dailyScopeHours += ($endMinutes - $startMinutes) / 60.0
    }
    $scopeHoursPerActiveWeekday = $dailyScopeHours
    $scopeHoursPerWeek = $dailyScopeHours * $scopeWeekdays.Count
    $scopeFractionOfWallClock = $scopeHoursPerWeek / 168.0
}
$scheduledPolicyGibPerDay = $allClockEquivalentGibPerDay * $scopeFractionOfWallClock
$scheduledPolicyReviewPagesPerDay = $allClockEquivalentReviewPagesPerDay * $scopeFractionOfWallClock
$scheduledPolicyGibPerActiveWeekday = $allClockEquivalentGibPerDay * ($scopeHoursPerActiveWeekday / 24.0)
$scheduledPolicyReviewPagesPerActiveWeekday = $allClockEquivalentReviewPagesPerDay * ($scopeHoursPerActiveWeekday / 24.0)
$currentAuditGibPerDay = if ($liveCollectionPaused) { 0.0 } else { $scheduledPolicyGibPerDay }
$avoidedAuditGibPerDay = [math]::Max(0.0, $allClockEquivalentGibPerDay - $currentAuditGibPerDay)
$runtime = $runtimeStatus.runtime
$runtimeBindingMatchesProduction = [bool]$runtime.production_binding.matches
$runtimeCandidateId = [string]$runtime.passage.candidate_id
$expectedInferenceSchedule = $policyJson.runtime_contract.inference_schedule
$liveInferenceSchedule = $runtime.passage.inference_schedule
$inferenceScheduleMatchesPolicy = (
    $null -ne $expectedInferenceSchedule -and
    $null -ne $liveInferenceSchedule -and
    [string]$liveInferenceSchedule.schedule_id -eq [string]$expectedInferenceSchedule.schedule_id -and
    [double]$liveInferenceSchedule.hot_refresh_ms -eq [double]$expectedInferenceSchedule.hot_refresh_ms -and
    [double]$liveInferenceSchedule.hold_ms -eq [double]$expectedInferenceSchedule.hold_ms -and
    [double]$liveInferenceSchedule.cold_refresh_ms -eq [double]$expectedInferenceSchedule.cold_refresh_ms -and
    [int]$liveInferenceSchedule.max_batch_size -eq [int]$expectedInferenceSchedule.max_batch_size
)
$recorderDiskFreeBytes = if ($null -ne $livePolicy.live.retention.disk_free_bytes) { [int64]$livePolicy.live.retention.disk_free_bytes } else { 0L }
$recorderDiskTotalBytes = if ($null -ne $livePolicy.live.retention.disk_total_bytes) { [int64]$livePolicy.live.retention.disk_total_bytes } else { 0L }
$bytesPerGiB = [math]::Pow(1024.0, 3.0)
$recorderDiskFreeGiB = $recorderDiskFreeBytes / $bytesPerGiB
$projectedActiveWeekdayBytes = $scheduledPolicyGibPerActiveWeekday * $bytesPerGiB
$storageActiveWeekdayEquivalents = if ($projectedActiveWeekdayBytes -gt 0) { $recorderDiskFreeBytes / $projectedActiveWeekdayBytes } else { $null }
$oneActiveWeekdayStorageHeadroom = ($projectedActiveWeekdayBytes -gt 0 -and $recorderDiskFreeBytes -ge $projectedActiveWeekdayBytes)
$recorderHealthReady = ([bool]$livePolicy.live.health_allowed -and $null -eq $livePolicy.live.last_error)
$clockSynchronized = (
    [bool]$livePolicy.live.clock.metadata_available -and
    [bool]$livePolicy.live.clock.ntp_enabled -and
    [bool]$livePolicy.live.clock.ntp_synchronized
)
$nextWindowOperationalPreflightReady = (
    -not $truthTargetReached -and
    [bool]$livePolicy.conformant -and
    $collectionStateHealthy -and
    $recorderHealthReady -and
    $clockSynchronized -and
    $runtimeBindingMatchesProduction -and
    $inferenceScheduleMatchesPolicy -and
    [bool]$scheduleProjection.exact_under_current_phase -and
    $oneActiveWeekdayStorageHeadroom
)
$runtimeCandidateTransferAuthorized = (
    $null -ne $candidateTransfer -and
    $runtimeCandidateId -eq [string]$candidateTransfer.candidate_id -and
    [string]$candidateTransfer.decision -eq "authorized_for_new_installed_camera_runtime_boundary" -and
    -not [bool]$candidateTransfer.candidate_tuned_after_transfer -and
    [bool]$candidateTransfer.prospective_acceptance_required
)
$inputQualifiedCollectorSupported = (
    $null -ne $livePolicy.live.PSObject.Properties["input_qualification_supported"] -and
    [bool]$livePolicy.live.input_qualification_supported
)
$hasTruthStoppingContract = $null -ne $prospectiveSummary.PSObject.Properties["truth_crossing_target"]
$frozenTruthCrossings = if ($hasTruthStoppingContract) { [int]$prospectiveSummary.frozen_truth_crossings } else { [int]$prospectiveSummary.truth_crossings }
$truthCrossingTarget = if ($hasTruthStoppingContract) { [int]$prospectiveSummary.truth_crossing_target } else { $null }
$truthCrossingsRemaining = if ($hasTruthStoppingContract) { [int]$prospectiveSummary.truth_crossings_remaining } else { $null }
$truthTargetReached = if ($hasTruthStoppingContract) { [bool]$prospectiveSummary.truth_target_reached } else { $false }
$truthCutoffSessionId = if ($hasTruthStoppingContract) { [string]$prospectiveSummary.truth_cutoff_session_id } else { "" }
$candidateBlindTruthReadyForScoring = if ($hasTruthStoppingContract) { [bool]$prospectiveSummary.candidate_blind_truth_ready_for_scoring } else { $false }
$missingExhaustiveTruthSessionIds = if ($hasTruthStoppingContract) { @($prospectiveSummary.missing_exhaustive_truth_session_ids) } else { @() }
$stoppingContractErrorCount = if ($hasTruthStoppingContract) { [int]$prospectiveSummary.stopping_contract_error_count } else { 0 }
$acceptanceScoreCoverageComplete = [bool]$acceptanceStatus.acceptance_checks.score_coverage_complete
$acceptanceLinkageComplete = [bool]$acceptanceStatus.linkage_review.complete
$detectorAcceptanceComplete = (
    [bool]$acceptanceStatus.acceptance_complete -and
    [bool]$acceptanceStatus.pass
)
$liveOriginalPolicyClosePreflightReady = (
    $chainHealthy -and
    $remoteClosedCovered -and
    [bool]$livePolicy.conformant -and
    $runtimeBindingMatchesProduction -and
    $inferenceScheduleMatchesPolicy -and
    $runtimeCandidateTransferAuthorized -and
    $inputQualifiedCollectorSupported -and
    [bool]$opportunityStatus.valid -and
    [int]$opportunityStatus.summary.ledger_gap_count -eq 0
)
$runtimeContractRetirementRecommended = (
    -not $productionPassageEnabled -and
    $null -eq $collectionClosure -and
    $candidateScoreArtifactCountForCollection -eq 0 -and
    $chainHealthy -and
    $remoteClosedCovered -and
    (
        -not $runtimeBindingMatchesProduction -or
        -not $inferenceScheduleMatchesPolicy -or
        -not $runtimeCandidateTransferAuthorized
    )
)

$nextAction = "wait_for_next_natural_audit"
$nextCommand = ".\dev.ps1 validate pilot-passage status"
if (-not $chainHealthy) {
    $nextAction = "repair_frozen_evidence_chain"
    $nextCommand = ".\dev.ps1 validate pilot-passage audit-status"
}
elseif ([int]$preservationSummary.new_session_count -gt 0) {
    $nextAction = "preserve_closed_audits"
    $nextCommand = ".\dev.ps1 validate pilot-passage preserve-new-audits"
}
elseif ($retiredCohortPauseHealthy) {
    $nextAction = if ($successorRejectedWithoutScoring) { "production_safe_passage_disabled" } else { "prepare_successor_evaluation_contract" }
    $nextCommand = ".\dev.ps1 validate pilot-passage status"
}
elseif ($truthTargetReached -and $null -eq $collectionClosure -and $runtimeContractRetirementRecommended) {
    $nextAction = "retire_superseded_runtime_contract"
    $nextCommand = ".\dev.ps1 validate pilot-passage retire-runtime-contract"
}
elseif ($truthTargetReached -and $null -eq $collectionClosure) {
    if ($liveOriginalPolicyClosePreflightReady) {
        $nextAction = "close_at_candidate_blind_truth_target"
        $nextCommand = ".\dev.ps1 validate pilot-passage close-at-truth-target"
    }
    else {
        $nextAction = "inspect_truth_target_close_preflight"
        $nextCommand = ".\dev.ps1 validate pilot-passage close-at-truth-target -PlanOnly"
    }
}
elseif (-not $collectionStateHealthy) {
    $nextAction = "restore_live_audit_policy_before_review"
    $nextCommand = ".\dev.ps1 validate pilot-passage policy-status"
}
elseif ([int]$prospectiveSummary.preserved_unselected_session_count -gt 0) {
    # Positive discovery has higher leverage while the fixed truth count is not
    # reached. The routine cycle scouts first, then surfaces the earliest safe
    # exhaustive cleanup item only when no scout confirmation is pending.
    $nextAction = "scout_preserved_audits_for_positive_truth"
    $nextCommand = ".\dev.ps1 validate pilot-passage cycle"
}
elseif ($null -ne $idleCleanup.next_item) {
    $nextAction = "reduce_guaranteed_cutoff_cleanup_debt"
    $nextCommand = [string]$idleCleanup.next_item.command
}
elseif ($closedCohortPauseHealthy -and $missingExhaustiveTruthSessionIds.Count -gt 0) {
    $nextAction = "finish_exhaustive_truth_inside_frozen_cutoff"
    $nextCommand = ".\dev.ps1 validate pilot-passage prospective-review"
}
elseif ($candidateBlindTruthReadyForScoring -and -not $acceptanceScoreCoverageComplete) {
    $nextAction = "open_saved_candidate_output_and_score_once"
    $nextCommand = ".\dev.ps1 validate pilot-passage score-prospective"
}
elseif ($acceptanceScoreCoverageComplete -and -not $acceptanceLinkageComplete) {
    $nextAction = "complete_hash_bound_wrong_person_review"
    $nextCommand = ".\dev.ps1 validate pilot-passage acceptance-status"
}
elseif ([bool]$acceptanceStatus.acceptance_complete -and [bool]$acceptanceStatus.pass) {
    $nextAction = "prospective_acceptance_passed"
    $nextCommand = ".\dev.ps1 validate pilot-passage acceptance-status"
}
elseif ([bool]$acceptanceStatus.acceptance_complete) {
    $nextAction = "prospective_acceptance_failed"
    $nextCommand = ".\dev.ps1 validate pilot-passage acceptance-status"
}
elseif (
    [bool]$livePolicy.conformant -and
    $null -ne $livePolicy.live.PSObject.Properties["current_time_in_scope"] -and
    -not [bool]$livePolicy.live.current_time_in_scope
) {
    $nextAction = "wait_for_next_in_scope_validation_window"
    $nextCommand = ".\dev.ps1 validate pilot-passage status"
}

$cleanRuntimeChangeBoundaryReady = (
    $chainHealthy -and
    $remoteClosedCovered -and
    $liveAuditIdle -and
    $collectionStateHealthy
)

$status = [pscustomobject]@{
    schema_version = 1
    mode = "pilot-passage-status"
    read_only = $true
    active_policy = [pscustomobject]@{
        path = $policyPath
        sha256 = [string]$activePolicy.sha256
        pointer_path = [string]$activePolicy.pointer_path
    }
    live_policy = [pscustomobject]@{
        conformant = [bool]$livePolicy.conformant
        operational_conformant = $collectionStateHealthy
        collection_state = $collectionState
        observed_at_utc = [string]$livePolicy.live.observed_at_utc
        health_allowed = [bool]$livePolicy.live.health_allowed
        health_reasons = @($livePolicy.live.health_reasons)
        clock = $livePolicy.live.clock
        validation_audit_active = [bool]$livePolicy.live.validation_audit_active
        duration_seconds = [double]$livePolicy.live.duration_seconds
        interval_seconds = [double]$livePolicy.live.interval_seconds
        jitter_seconds = [double]$livePolicy.live.jitter_seconds
        output_width = [int]$livePolicy.live.output_width
        output_height = [int]$livePolicy.live.output_height
        next_validation_audit_seconds = $livePolicy.live.next_validation_audit_seconds
        missed_count = [int]$livePolicy.live.missed_count
        reset_count = [int]$livePolicy.live.reset_count
        input_qualification_supported = $inputQualifiedCollectorSupported
        require_passage_input_usable = [bool]$livePolicy.live.require_passage_input_usable
        local_utc_offset_minutes = [int]$livePolicy.live.local_utc_offset_minutes
        iso_weekdays = @($livePolicy.live.iso_weekdays)
        local_time_windows = @($livePolicy.live.local_time_windows)
        current_time_in_scope = [bool]$livePolicy.live.current_time_in_scope
        opportunity_count = [int]$livePolicy.live.opportunity_count
        input_usable_count = [int]$livePolicy.live.input_usable_count
        input_unavailable_count = [int]$livePolicy.live.input_unavailable_count
        input_unknown_count = [int]$livePolicy.live.input_unknown_count
        operational_missed_count = [int]$livePolicy.live.operational_missed_count
        writer_drops = [int]$livePolicy.live.writer_drops
        last_error = $livePolicy.live.last_error
        retention = $livePolicy.live.retention
        mismatches = @($livePolicy.mismatches)
    }
    next_window_preflight = [pscustomobject]@{
        operational_only_not_acceptance_gate = $true
        ready_for_next_in_scope_window = $nextWindowOperationalPreflightReady
        projected_schedule = $scheduleProjection
        recorder_health_ready = $recorderHealthReady
        clock_synchronized = $clockSynchronized
        clock = $livePolicy.live.clock
        storage = [pscustomobject]@{
            disk_free_bytes = $recorderDiskFreeBytes
            disk_total_bytes = $recorderDiskTotalBytes
            disk_free_gib = [math]::Round($recorderDiskFreeGiB, 3)
            projected_gib_per_active_weekday = [math]::Round($scheduledPolicyGibPerActiveWeekday, 4)
            free_active_weekday_equivalents = if ($null -eq $storageActiveWeekdayEquivalents) { $null } else { [math]::Round($storageActiveWeekdayEquivalents, 3) }
            one_active_weekday_headroom = $oneActiveWeekdayStorageHeadroom
            retention_run_count = [int]$livePolicy.live.retention.run_count
            retention_running = [bool]$livePolicy.live.retention.running
            retention_last_completed_at_utc = [string]$livePolicy.live.retention.last_completed_at_utc
        }
        assumptions = @(
            "projection stays exact only while the recorder remains on the same persisted zero-jitter schedule phase",
            "a Jetson reboot or policy change requires recomputing the projection",
            "Jetson NTP synchronization is an operational preflight check, not a new acceptance gate",
            "storage headroom is an operational warning only and does not change the frozen cohort or acceptance gates"
        )
    }
    live_runtime = [pscustomobject]@{
        status_age_seconds = $runtime.status_age_seconds
        engine_state = [string]$runtime.engine.state
        passage_enabled = [bool]$runtime.passage.enabled
        shadow_only = [bool]$runtime.passage.shadow_only
        mode = [string]$runtime.passage.mode
        candidate_id = $runtimeCandidateId
        profile_sha256 = [string]$runtime.passage.profile_sha256
        personvit_model_sha256 = [string]$runtime.passage.personvit_model_sha256
        matches_deployed_production_binding = $runtimeBindingMatchesProduction
        inference_schedule = $liveInferenceSchedule
        inference_schedule_matches_policy = $inferenceScheduleMatchesPolicy
        inside_signal = $runtime.streams.A.detector_signal
        outside_signal = $runtime.streams.B.detector_signal
        inside_processed_fps_2s = $runtime.streams.A.processed_fps_2s
        outside_processed_fps_2s = $runtime.streams.B.processed_fps_2s
    }
    remote_audits = [pscustomobject]@{
        marked_session_count = [int]$inboxSummary.marked_session_count
        completed_session_count = [int]$inboxSummary.complete_session_count
        fetch_ready_session_count = [int]$inboxSummary.fetch_ready_session_count
        acquisition_fault_candidate_count = [int]$inboxSummary.acquisition_fault_candidate_count
        historical_marker_only_session_count = [int]$inboxSummary.marker_only_session_count
    }
    preservation = [pscustomobject]@{
        covered_completed_session_count = [int]$preservationSummary.covered_complete_session_count
        uncovered_completed_session_count = [int]$preservationSummary.new_session_count
        fetch_backlog_session_count = [int]$preservationSummary.new_fetch_session_count
        acquisition_fault_backlog_session_count = [int]$preservationSummary.new_acquisition_fault_session_count
        uncovered_session_ids = @($preservation.new_session_ids)
        acquisition_fault_backlog = @($preservation.new_acquisition_fault_sessions)
    }
    collection_closure = if ($null -ne $collectionClosure) {
        [pscustomobject]@{
            path = [string]$collectionClosure.path
            sha256 = [string]$collectionClosure.sha256
            last_included_session_id = $closureLastSessionId
            latest_completed_remote_session_id = $latestCompletedSessionId
            matches_latest_completed_remote_session = $closureMatchesLatestCompleted
            truth_target_boundary_expected = $truthTargetClosureExpected
            matches_declared_cohort_boundary = $closureMatchesDeclaredBoundary
            qualification_eligible = $closureQualificationEligible
            qualification_ineligibility_reason = $closureQualificationIneligibilityReason
            reason = [string]$collectionClosure.reason
            resume_requires_new_prospective_policy = [bool]$collectionClosure.resume_requires_new_prospective_policy
        }
    }
    else {
        $null
    }
    successor_evaluation = if ($successorRejectedWithoutScoring) {
        [pscustomobject]@{
            path = $successorRejectionPath
            sha256 = (Get-FileHash -LiteralPath $successorRejectionPath -Algorithm SHA256).Hash.ToLowerInvariant()
            candidate = [string]$successorRejection.candidate
            decision = [string]$successorRejection.decision
            performance_failure_claimed = [bool]$successorRejection.performance_failure_claimed
            candidate_output_generated_or_opened = [bool]$successorRejection.candidate_output_generated_or_opened
            candidate_output_consulted = [bool]$successorRejection.candidate_output_consulted
            narrow_runtime_contract_id = [string]$successorRejection.narrow_successor_runtime_contract.contract_id
            production_safe_state_at_freeze = $successorRejection.production_safe_state_at_freeze
        }
    }
    else {
        $null
    }
    audit_capacity = [pscustomobject]@{
        observation_session_count = [int]$storageObservation.selection.selected_session_count
        observation_first_session_id = [string]$storageObservation.selection.first_session_id
        observation_last_session_id = [string]$storageObservation.selection.last_session_id
        observed_mib_per_high_rate_minute = [double]$storageObservation.observation.observed_mib_per_high_rate_minute
        observed_mean_mib_per_audit = [double]$storageObservation.observation.mean_media_mib_per_audit
        population_scope = if ($isLocalClockScoped) { "predeclared_local_clock_stratum" } else { "all_clock" }
        in_scope_hours_per_week = $scopeHoursPerWeek
        in_scope_hours_per_active_weekday = $scopeHoursPerActiveWeekday
        in_scope_fraction_of_wall_clock = $scopeFractionOfWallClock
        all_clock_equivalent_gib_per_day = $allClockEquivalentGibPerDay
        all_clock_equivalent_review_pages_per_day = $allClockEquivalentReviewPagesPerDay
        scheduled_policy_projected_gib_per_day = $scheduledPolicyGibPerDay
        scheduled_policy_projected_review_pages_per_day = $scheduledPolicyReviewPagesPerDay
        scheduled_policy_projected_gib_per_active_weekday = $scheduledPolicyGibPerActiveWeekday
        scheduled_policy_projected_review_pages_per_active_weekday = $scheduledPolicyReviewPagesPerActiveWeekday
        current_validation_audit_projected_gib_per_day = $currentAuditGibPerDay
        avoided_validation_audit_gib_per_day = $avoidedAuditGibPerDay
        basis = [string]$policyCapacity.storage_estimate.basis
    }
    audit_opportunities = [pscustomobject]@{
        valid = [bool]$opportunityStatus.valid
        population_scope = [string]$opportunityStatus.summary.opportunity_population_scope
        scheduled_opportunity_count = [int]$opportunityStatus.summary.scheduled_opportunity_count
        ledger_explained_opportunity_count = [int]$opportunityStatus.summary.ledger_explained_opportunity_count
        ledger_gap_count = [int]$opportunityStatus.summary.ledger_gap_count
        input_usable_count = [int]$opportunityStatus.summary.input_usable_count
        input_unavailable_count = [int]$opportunityStatus.summary.input_unavailable_count
        input_unknown_count = [int]$opportunityStatus.summary.input_unknown_count
        recording_started_count = [int]$opportunityStatus.summary.recording_started_count
        recording_start_failed_count = [int]$opportunityStatus.summary.recording_start_failed_count
        operational_missed_count = [int]$opportunityStatus.summary.operational_missed_count
        decision_capable_fraction = $opportunityStatus.summary.decision_capable_fraction
        decision_capable_fraction_all_clock = $opportunityStatus.summary.decision_capable_fraction_all_clock
        decision_capable_fraction_in_scope = $opportunityStatus.summary.decision_capable_fraction_in_scope
        decision_capable_wilson_lower95 = $opportunityStatus.summary.decision_capable_wilson_lower95
        decision_capable_wilson_upper95 = $opportunityStatus.summary.decision_capable_wilson_upper95
        started_session_ids = @($opportunityStatus.started_session_ids)
        errors = @($opportunityStatus.errors)
    }
    prospective_evidence = [pscustomobject]@{
        selected_session_count = [int]$prospectiveSummary.selected_session_count
        scored_session_count = [int]$prospectiveSummary.scored_session_count
        acquisition_fault_session_count = [int]$prospectiveSummary.acquisition_fault_session_count
        acquisition_fault_session_fraction = $prospectiveSummary.acquisition_fault_session_fraction
        unspent_session_count = [int]$prospectiveSummary.unspent_session_count
        preserved_unselected_session_count = [int]$prospectiveSummary.preserved_unselected_session_count
        acceptance_error_budget = $prospective.acceptance_error_budget
        frozen_truth_crossings = $frozenTruthCrossings
        truth_crossing_target = $truthCrossingTarget
        truth_crossings_remaining = $truthCrossingsRemaining
        truth_target_reached = $truthTargetReached
        truth_cutoff_session_id = $truthCutoffSessionId
        exhaustive_truth_session_count = if ($hasTruthStoppingContract) { [int]$prospectiveSummary.exhaustive_truth_session_count } else { 0 }
        missing_exhaustive_truth_session_ids = $missingExhaustiveTruthSessionIds
        candidate_blind_truth_ready_for_scoring = $candidateBlindTruthReadyForScoring
        candidate_score_artifact_count = if ($hasTruthStoppingContract) { [int]$prospectiveSummary.candidate_score_artifact_count } else { [int]$prospectiveSummary.scored_selection_count }
        stopping_contract_error_count = $stoppingContractErrorCount
        stopping_contract_errors = @($prospective.stopping_contract_errors)
        truth_crossings = $prospectiveSummary.truth_crossings
        true_positive = $prospectiveSummary.true_positive
        false_positive = $prospectiveSummary.false_positive
        false_negative = $prospectiveSummary.false_negative
        unclassified_event_count = $prospectiveSummary.unclassified_event_count
        recall = $prospectiveSummary.recall
        recall_wilson_lower95 = $prospectiveSummary.recall_wilson_lower95
        recall_wilson_upper95 = $prospectiveSummary.recall_wilson_upper95
        chain_error_count = [int]$prospectiveSummary.chain_error_count
    }
    idle_truth_cleanup = [pscustomobject]@{
        active = [bool]$idleCleanup.active
        strategy = [string]$idleCleanup.strategy
        candidate_count = [int]$idleCleanup.candidate_count
        next_item = $idleCleanup.next_item
        next_action = [string]$idleCleanup.next_action
        errors = @($idleCleanup.errors)
    }
    prospective_acceptance = [pscustomobject]@{
        complete = [bool]$acceptanceStatus.acceptance_complete
        pass = $acceptanceStatus.pass
        score_coverage_complete = $acceptanceScoreCoverageComplete
        missing_score_session_ids = @($acceptanceStatus.score_coverage.missing_session_ids)
        linkage_complete = $acceptanceLinkageComplete
        wrong_person_event_count = $acceptanceStatus.linkage_review.wrong_person_events
        truth_crossings = [int]$acceptanceStatus.score.truth_crossings
        true_positive = $acceptanceStatus.score.true_positive
        false_positive = $acceptanceStatus.score.false_positive
        false_negative = $acceptanceStatus.score.false_negative
        wrong_direction_event_count = $acceptanceStatus.score.wrong_direction_event_count
        unclassified_event_count = $acceptanceStatus.score.unclassified_event_count
        precision = $acceptanceStatus.score.precision
        precision_wilson_lower95 = $acceptanceStatus.score.precision_wilson_lower95
        recall = $acceptanceStatus.score.recall
        recall_wilson_lower95 = $acceptanceStatus.score.recall_wilson_lower95
        false_event_wilson_upper95 = $acceptanceStatus.score.false_event_wilson_upper95
        checks = $acceptanceStatus.acceptance_checks
        errors = @($acceptanceStatus.errors)
    }
    scheduler_qualification = [pscustomobject]@{
        state = if ($inferenceScheduleMatchesPolicy) { "live_policy_bound" } else { "live_policy_mismatch" }
        expected = $expectedInferenceSchedule
        live = $liveInferenceSchedule
        matches_policy = $inferenceScheduleMatchesPolicy
        historical_hardware_qualification = $schedulerQualification
    }
    candidate_transfer = $candidateTransfer
    gates = [pscustomobject]@{
        frozen_chain_healthy = $chainHealthy
        all_currently_closed_remote_audits_frozen = $remoteClosedCovered
        live_audit_idle = $liveAuditIdle
        live_policy_conformant = [bool]$livePolicy.conformant
        truth_target_pause_healthy = $truthTargetPauseHealthy
        closed_cohort_pause_healthy = $closedCohortPauseHealthy
        retired_cohort_pause_healthy = $retiredCohortPauseHealthy
        collection_state_healthy = $collectionStateHealthy
        clean_runtime_change_boundary_ready = $cleanRuntimeChangeBoundaryReady
        live_runtime_matches_production_binding = $runtimeBindingMatchesProduction
        live_inference_schedule_matches_policy = $inferenceScheduleMatchesPolicy
        live_candidate_transfer_authorized = $runtimeCandidateTransferAuthorized
        input_qualified_collector_supported = $inputQualifiedCollectorSupported
        opportunity_ledger_valid = [bool]$opportunityStatus.valid
        original_policy_close_preflight_ready = $liveOriginalPolicyClosePreflightReady
        runtime_contract_retirement_recommended = $runtimeContractRetirementRecommended
        production_passage_enabled = $productionPassageEnabled
        prospective_truth_target_reached = $truthTargetReached
        candidate_blind_truth_ready_for_scoring = $candidateBlindTruthReadyForScoring
        detector_acceptance_complete = $detectorAcceptanceComplete
    }
    next_action = $nextAction
    next_command = $nextCommand
}

if ($Compact) {
    [pscustomobject]@{
        schema_version = 1
        mode = "pilot-passage-status-compact"
        read_only = $true
        collection_state = $collectionState
        audit_active = [bool]$livePolicy.live.validation_audit_active
        audit_interval_seconds = [double]$livePolicy.live.interval_seconds
        production = [pscustomobject]@{
            engine_state = [string]$runtime.engine.state
            passage_enabled = [bool]$runtime.passage.enabled
            learned_body_reid_enabled = [bool]$productionConfig.body_reid.enabled
        }
        evidence = [pscustomobject]@{
            completed_audits = [int]$inboxSummary.complete_session_count
            covered_completed_audits = [int]$preservationSummary.covered_complete_session_count
            uncovered_completed_audits = [int]$preservationSummary.new_session_count
            fetch_backlog = [int]$preservationSummary.new_fetch_session_count
            acquisition_fault_backlog = [int]$preservationSummary.new_acquisition_fault_session_count
            frozen_chain_healthy = $chainHealthy
        }
        retirement = [pscustomobject]@{
            closure_present = $null -ne $collectionClosure
            closure_qualification_eligible = $closureQualificationEligible
            last_included_session_id = $closureLastSessionId
            resume_requires_new_prospective_policy = if ($null -eq $collectionClosure) { $false } else { [bool]$collectionClosure.resume_requires_new_prospective_policy }
            retired_cohort_pause_healthy = $retiredCohortPauseHealthy
        }
        successor = if ($successorRejectedWithoutScoring) {
            [pscustomobject]@{
                candidate = [string]$successorRejection.candidate
                decision = [string]$successorRejection.decision
                candidate_output_generated_or_opened = [bool]$successorRejection.candidate_output_generated_or_opened
                candidate_output_consulted = [bool]$successorRejection.candidate_output_consulted
            }
        }
        else {
            $null
        }
        state_healthy = $collectionStateHealthy
        next_action = $nextAction
        next_command = $nextCommand
    } | ConvertTo-Json -Depth 6
}
else {
    $status | ConvertTo-Json -Depth 9
}
