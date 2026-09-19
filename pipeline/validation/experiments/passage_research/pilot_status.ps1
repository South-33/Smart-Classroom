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
changes recorder/runtime state. It is the reviewer-facing source for dynamic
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
$agentHandoffHelper = Join-Path $PSScriptRoot "pilot_agent_handoff.ps1"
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

function Get-PilotAuditScheduleProjection {
    param(
        [Parameter(Mandatory = $true)]$LivePolicy
    )
    $scheduleIntervalSeconds = [double]$LivePolicy.live.interval_seconds
    $nextAuditDeadline = $LivePolicy.live.next_validation_audit_seconds
    if ($scheduleIntervalSeconds -eq 0.0 -or $null -eq $nextAuditDeadline) {
        return [pscustomobject]@{
            schema_version = 1
            purpose = "read-only projection of the next predeclared in-scope validation-audit deadline"
            state = if ($scheduleIntervalSeconds -eq 0.0) { "paused" } else { "unavailable_missing_deadline" }
            exact_under_current_phase = $false
            candidate_output_consulted = $false
            changes_frozen_schedule = $false
            observed_at_utc = [string]$LivePolicy.live.observed_at_utc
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

    $scheduleProjectionArgs = @(
        "-m", $harnessModule,
        "audit-schedule-projection",
        "--observed-at-utc", ([string]$LivePolicy.live.observed_at_utc),
        "--next-deadline-seconds", ([string]$nextAuditDeadline),
        "--interval-seconds", ([string]$scheduleIntervalSeconds),
        "--duration-seconds", ([string]$LivePolicy.live.duration_seconds),
        "--jitter-seconds", ([string]$LivePolicy.live.jitter_seconds),
        "--local-utc-offset-minutes", ([string]$LivePolicy.live.local_utc_offset_minutes)
    )
    foreach ($weekday in @($LivePolicy.live.iso_weekdays)) {
        $scheduleProjectionArgs += @("--iso-weekday", ([string]$weekday))
    }
    foreach ($window in @($LivePolicy.live.local_time_windows)) {
        $scheduleProjectionArgs += @("--local-time-window", ([string]$window))
    }
    return Invoke-JsonNative -Command $python -Arguments $scheduleProjectionArgs -FailureMessage "Pilot passage next-window schedule projection failed"
}

function Get-PilotStatusNextStep {
    param(
        [Parameter(Mandatory = $true)][string]$NextAction,
        [AllowNull()][string]$NextCommand,
        [AllowNull()]$ScheduleProjection
    )
    if (
        $NextAction -eq "wait_for_next_in_scope_validation_window" -and
        $null -ne $ScheduleProjection -and
        [string]$ScheduleProjection.projected_end_local
    ) {
        return Get-PilotAuditResumeStep -ScheduleProjection $ScheduleProjection
    }
    if (-not [string]::IsNullOrWhiteSpace($NextCommand)) {
        return [pscustomobject]@{
            kind = "run_command"
            owner = "active_coding_agent"
            command = $NextCommand
            instruction = $NextAction
        }
    }
    return $null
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
if (-not (Test-Path -LiteralPath $agentHandoffHelper -PathType Leaf)) {
    throw "Pilot agent-handoff helper is missing: $agentHandoffHelper"
}

. $policyHelper
. $agentHandoffHelper
$policyState = Get-PilotProspectivePolicyState -RepoRoot $repoRoot
$productionConfigPath = Join-Path $repoRoot "config.json"
if (-not (Test-Path -LiteralPath $productionConfigPath -PathType Leaf)) {
    throw "Production config is missing: $productionConfigPath"
}
$productionConfig = Get-Content -LiteralPath $productionConfigPath -Raw -Encoding UTF8 | ConvertFrom-Json
$productionPassageEnabled = [bool]$productionConfig.passage.enabled

if (-not [bool]$policyState.active) {
    $runtimeStatus = Invoke-JsonNative -Command "powershell" -Arguments @(
        "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $transferScript,
        "runtime-status"
    ) -FailureMessage "Pilot passage live runtime-boundary status failed"
    $runtime = $runtimeStatus.runtime
    $opportunitySnapshot = Invoke-JsonNative -Command "powershell" -Arguments @(
        "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $transferScript,
        "opportunities"
    ) -FailureMessage "Pilot passage opportunity snapshot failed"
    $collector = $opportunitySnapshot.collector
    $persistedSchedule = $opportunitySnapshot.persisted_schedule

    $configuredModelPath = [string]$productionConfig.passage.model_path
    $resolvedModelPath = if ([System.IO.Path]::IsPathRooted($configuredModelPath)) {
        $configuredModelPath
    }
    else {
        Join-Path $repoRoot $configuredModelPath
    }
    $expectedModelSha = if ($productionPassageEnabled -and (Test-Path -LiteralPath $resolvedModelPath -PathType Leaf)) {
        (Get-FileHash -LiteralPath $resolvedModelPath -Algorithm SHA256).Hash.ToLowerInvariant()
    }
    else {
        $null
    }
    $runtimeModelSha = ([string]$runtime.passage.model_sha256).ToLowerInvariant()
    $runtimeMatchesProduction = (
        [bool]$runtime.passage.enabled -eq $productionPassageEnabled -and
        [string]$runtime.passage.mode -eq [string]$productionConfig.passage.mode -and
        [string]$runtime.passage.candidate_id -eq [string]$productionConfig.passage.candidate_id -and
        $expectedModelSha -and
        $runtimeModelSha -eq $expectedModelSha
    )
    $pausedScheduleHealthy = (
        -not [bool]$collector.validation_audit_active -and
        [double]$collector.interval_seconds -eq 0.0 -and
        [bool]$collector.schedule_persisted -and
        ($null -eq $collector.next_monotonic_seconds -or [double]$collector.next_monotonic_seconds -le 0.0) -and
        ($null -eq $persistedSchedule.next_monotonic_seconds -or [double]$persistedSchedule.next_monotonic_seconds -le 0.0)
    )
    $stateHealthy = $pausedScheduleHealthy -and $runtimeMatchesProduction
    $nextAction = if ($stateHealthy) {
        "freeze a candidate-blind successor prospective policy bound to the current pilot before resuming validation audits"
    }
    else {
        "repair the paused recorder/runtime production binding before freezing a successor prospective policy"
    }

    $inactiveStatus = [pscustomobject]@{
        schema_version = 2
        mode = "pilot-passage-status"
        read_only = $true
        prospective_policy = [pscustomobject]@{
            state = "inactive"
            active = $false
            reason = [string]$policyState.reason
            pointer_path = [string]$policyState.pointer_path
            retirement_closure_path = [string]$policyState.retirement_closure_path
            retired_policy_path = [string]$policyState.retired_policy_path
            retired_policy_sha256 = [string]$policyState.retired_policy_sha256
        }
        collection = [pscustomobject]@{
            state = "paused_no_active_policy"
            healthy = $pausedScheduleHealthy
            validation_audit_active = [bool]$collector.validation_audit_active
            duration_seconds = [double]$collector.duration_seconds
            interval_seconds = [double]$collector.interval_seconds
            jitter_seconds = [double]$collector.jitter_seconds
            next_monotonic_seconds = $collector.next_monotonic_seconds
            schedule_persisted = [bool]$collector.schedule_persisted
            opportunity_count = [int]$collector.opportunity_count
            input_usable_count = [int]$collector.input_usable_count
            input_unavailable_count = [int]$collector.input_unavailable_count
            operational_missed_count = [int]$collector.operational_missed_count
        }
        production = [pscustomobject]@{
            engine_state = [string]$runtime.engine.state
            passage_enabled = [bool]$runtime.passage.enabled
            passage_mode = [string]$runtime.passage.mode
            candidate_id = [string]$runtime.passage.candidate_id
            model_sha256 = $runtimeModelSha
            expected_model_sha256 = $expectedModelSha
            matches_root_config = $runtimeMatchesProduction
            learned_body_reid_enabled = [bool]$productionConfig.body_reid.enabled
            inside_processed_fps_2s = $runtime.streams.A.processed_fps_2s
            outside_processed_fps_2s = $runtime.streams.B.processed_fps_2s
        }
        state_healthy = $stateHealthy
        next_action = $nextAction
        next_command = $null
    }

    if ($Compact) {
        [pscustomobject]@{
            schema_version = 2
            mode = "pilot-passage-status-compact"
            read_only = $true
            collection_state = "paused_no_active_policy"
            audit_active = [bool]$collector.validation_audit_active
            audit_interval_seconds = [double]$collector.interval_seconds
            active_prospective_policy = $false
            production = $inactiveStatus.production
            retirement = [pscustomobject]@{
                closure_present = $true
                retirement_closure_path = [string]$policyState.retirement_closure_path
                resume_requires_new_prospective_policy = $true
            }
            state_healthy = $stateHealthy
            next_action = $nextAction
            next_command = $null
        } | ConvertTo-Json -Depth 7
    }
    else {
        $inactiveStatus | ConvertTo-Json -Depth 8
    }
    exit 0
}

$activePolicy = Get-PilotActiveProspectivePolicy -RepoRoot $repoRoot
$policyPath = [string]$activePolicy.path
$policyJson = Get-Content -LiteralPath $policyPath -Raw -Encoding UTF8 | ConvertFrom-Json
if ([string]$policyJson.policy_family -eq "anonymous_track_sequence_pilot_v1") {
    $livePolicy = Invoke-JsonNative -Command "powershell" -Arguments @(
        "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $transferScript,
        "policy-status", "-Policy", $policyPath
    ) -FailureMessage "Anonymous pilot live policy status failed"
    $runtimeStatus = Invoke-JsonNative -Command "powershell" -Arguments @(
        "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $transferScript,
        "runtime-status"
    ) -FailureMessage "Anonymous pilot runtime-boundary status failed"
    $runtime = $runtimeStatus.runtime
    $opportunitySnapshot = Invoke-JsonNative -Command "powershell" -Arguments @(
        "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $transferScript,
        "opportunities"
    ) -FailureMessage "Anonymous pilot opportunity snapshot failed"
    $inbox = Invoke-JsonNative -Command "powershell" -Arguments @(
        "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $transferScript,
        "inbox"
    ) -FailureMessage "Anonymous pilot audit inbox failed"

    $tempRoot = Join-Path ([System.IO.Path]::GetTempPath()) "smartcampus-anon-status-$PID-$([guid]::NewGuid().ToString('N'))"
    New-Item -ItemType Directory -Force -Path $tempRoot | Out-Null
    try {
        $opportunityPath = Join-Path $tempRoot "opportunities.json"
        $opportunitySnapshot | ConvertTo-Json -Depth 14 | Set-Content -LiteralPath $opportunityPath -Encoding UTF8
        $inboxPath = Join-Path $tempRoot "inbox.json"
        $inbox | ConvertTo-Json -Depth 12 | Set-Content -LiteralPath $inboxPath -Encoding UTF8

        $opportunityStatus = Invoke-JsonNative -Command $python -Arguments @(
            "-m", $harnessModule,
            "audit-opportunity-status",
            "--snapshot", $opportunityPath,
            "--policy", $policyPath
        ) -FailureMessage "Anonymous pilot opportunity verification failed"
        $preservation = Invoke-JsonNative -Command $python -Arguments @(
            "-m", $harnessModule,
            "audit-preservation-plan",
            "--inbox", $inboxPath,
            "--frozen-dir", $frozenDir
        ) -FailureMessage "Anonymous pilot preservation planning failed"
        $prospective = Invoke-JsonNative -Command $python -Arguments @(
            "-m", $harnessModule,
            "prospective-audit-status",
            "--frozen-dir", $frozenDir,
            "--policy", $policyPath
        ) -FailureMessage "Anonymous pilot prospective status failed"
        $policyCapacity = Invoke-JsonNative -Command $python -Arguments @(
            "-m", $harnessModule,
            "audit-policy-capacity",
            "--duration-seconds", ([string]$policyJson.capture_contract.expected_duration_seconds),
            "--interval-seconds", ([string]$policyJson.collection_schedule.audit_interval_seconds),
            "--jitter-seconds", ([string]$policyJson.collection_schedule.audit_jitter_seconds),
            "--frozen-dir", $frozenDir,
            "--recent-storage-limit", "12"
        ) -FailureMessage "Anonymous pilot audit capacity projection failed"
        $targetReachedForPlanning = [bool]$prospective.summary.truth_target_reached
        $closureForPlanning = $prospective.collection_closure
        if (-not $targetReachedForPlanning -and $null -eq $closureForPlanning) {
            $idleCleanup = Invoke-JsonNative -Command $python -Arguments @(
                "-m", $harnessModule,
                "prospective-idle-cleanup-plan",
                "--frozen-dir", $frozenDir,
                "--policy", $policyPath
            ) -FailureMessage "Anonymous pilot idle cleanup planning failed"
        }
        else {
            $idleCleanup = [pscustomobject]@{
                active = $false
                next_item = $null
                next_action = if ($targetReachedForPlanning) {
                    "close_cohort_at_candidate_blind_truth_target"
                }
                else {
                    "closed_cohort"
                }
            }
        }
        # Acceptance cannot become actionable while the candidate-blind truth
        # target is still open. Avoid another full frozen-directory scan on the
        # common read-only status path; run it only once the target or closure
        # exists.
        if ($targetReachedForPlanning -or $null -ne $closureForPlanning) {
            $acceptanceStatus = Invoke-JsonNative -Command $python -Arguments @(
                "-m", $harnessModule,
                "prospective-acceptance-status",
                "--frozen-dir", $frozenDir,
                "--policy", $policyPath
            ) -FailureMessage "Anonymous pilot prospective acceptance status failed"
        }
        else {
            $acceptanceStatus = [pscustomobject]@{
                acceptance_complete = $false
                pass = $null
                score = $null
                acceptance_checks = $null
                errors = @()
            }
        }
    }
    finally {
        Remove-Item -LiteralPath $tempRoot -Recurse -Force -ErrorAction SilentlyContinue
    }
    $scheduleProjection = Get-PilotAuditScheduleProjection -LivePolicy $livePolicy
    $scopeMinutesPerActiveWeekday = 0.0
    foreach ($window in @($policyJson.collection_schedule.local_time_windows)) {
        if ([string]$window -notmatch '^(\d{2}):(\d{2})-(\d{2}):(\d{2})$') {
            throw "Invalid frozen local time window while computing audit storage headroom: $window"
        }
        $startMinute = ([int]$Matches[1] * 60) + [int]$Matches[2]
        $endMinute = ([int]$Matches[3] * 60) + [int]$Matches[4]
        if ($endMinute -lt $startMinute) { $endMinute += 24 * 60 }
        $scopeMinutesPerActiveWeekday += [double]($endMinute - $startMinute)
    }
    $highRateDutyCycle = (
        [double]$policyJson.capture_contract.expected_duration_seconds /
        [double]$policyJson.collection_schedule.audit_interval_seconds
    )
    $projectedHighRateMinutesPerActiveWeekdayUpperBound = $scopeMinutesPerActiveWeekday * $highRateDutyCycle
    $projectedGiBPerActiveWeekdayUpperBound = (
        [double]$policyCapacity.storage_estimate.media_mib_per_high_rate_minute *
        $projectedHighRateMinutesPerActiveWeekdayUpperBound /
        1024.0
    )
    $diskFreeGiB = if ($null -ne $livePolicy.live.retention.disk_free_bytes) {
        [double]$livePolicy.live.retention.disk_free_bytes / 1GB
    }
    else { 0.0 }
    $freeActiveWeekdayEquivalentsLowerBound = if ($projectedGiBPerActiveWeekdayUpperBound -gt 0.0) {
        $diskFreeGiB / $projectedGiBPerActiveWeekdayUpperBound
    }
    else { $null }

    $runtimeBindingMatchesProduction = $true
    foreach ($property in $policyJson.runtime_contract.expected_live_binding.PSObject.Properties) {
        $key = [string]$property.Name
        if ($runtime.passage.$key -ne $property.Value) {
            $runtimeBindingMatchesProduction = $false
            break
        }
    }
    $prospectiveSummary = $prospective.summary
    $chainHealthy = (
        [int]$prospectiveSummary.chain_error_count -eq 0 -and
        [int]$prospectiveSummary.stopping_contract_error_count -eq 0
    )
    $remoteClosedCovered = [int]$preservation.summary.new_session_count -eq 0
    $liveCollectionPaused = (
        [double]$livePolicy.live.interval_seconds -eq 0.0 -and
        -not [bool]$livePolicy.live.validation_audit_active
    )
    $truthTargetReached = [bool]$prospectiveSummary.truth_target_reached
    $collectionClosure = $prospective.collection_closure
    $candidateScoreCount = [int]$prospectiveSummary.candidate_score_artifact_count
    $truthTargetPauseHealthy = (
        $liveCollectionPaused -and
        $null -eq $collectionClosure -and
        $truthTargetReached -and
        $candidateScoreCount -eq 0 -and
        $chainHealthy -and
        $remoteClosedCovered
    )
    $closedCohortPauseHealthy = (
        $liveCollectionPaused -and
        $null -ne $collectionClosure -and
        [bool]$collectionClosure.resume_requires_new_prospective_policy -and
        $chainHealthy -and
        $remoteClosedCovered
    )
    $scheduledOpenHealthy = (
        [bool]$livePolicy.conformant -and
        [bool]$opportunityStatus.valid -and
        $runtimeBindingMatchesProduction -and
        $chainHealthy
    )
    $collectionStateHealthy = (
        $scheduledOpenHealthy -or $truthTargetPauseHealthy -or $closedCohortPauseHealthy
    )
    $collectionState = if ($closedCohortPauseHealthy) {
        "paused_closed_cohort"
    }
    elseif ($truthTargetPauseHealthy) {
        "paused_truth_target"
    }
    elseif ($scheduledOpenHealthy) {
        "scheduled_open_cohort"
    }
    elseif ($liveCollectionPaused) {
        "unexpected_pause"
    }
    else {
        "unexpected_policy_drift"
    }
    $latestCompletedSessionId = [string](
        $inbox.sessions |
            Where-Object { [bool]$_.completed_for_disposition } |
            Sort-Object session_id |
            Select-Object -Last 1 -ExpandProperty session_id
    )
    $candidateBlindTruthReady = [bool]$prospectiveSummary.candidate_blind_truth_ready_for_scoring
    $scoreCoverageComplete = (
        $null -ne $collectionClosure -and
        $null -ne $acceptanceStatus.acceptance_checks -and
        [bool]$acceptanceStatus.acceptance_checks.score_coverage_complete
    )
    $linkageComplete = (
        $scoreCoverageComplete -and
        $null -ne $acceptanceStatus.linkage_review -and
        [bool]$acceptanceStatus.linkage_review.complete
    )
    $acceptanceComplete = [bool]$acceptanceStatus.acceptance_complete
    $acceptancePassed = $acceptanceComplete -and $acceptanceStatus.pass -eq $true
    $acceptanceFailed = $acceptanceComplete -and $acceptanceStatus.pass -eq $false
    $nextAction = if (-not $runtimeBindingMatchesProduction) {
        "repair_live_passage_binding_before_using_prospective_evidence"
    }
    elseif (-not $chainHealthy) {
        "inspect_frozen_prospective_chain_errors"
    }
    elseif (-not [bool]$opportunityStatus.valid) {
        "repair_validation_audit_opportunity_ledger"
    }
    elseif (-not $remoteClosedCovered) {
        "preserve_completed_validation_audits"
    }
    elseif ($truthTargetReached -and $null -eq $collectionClosure) {
        "close_cohort_at_candidate_blind_truth_target"
    }
    elseif ($null -ne $collectionClosure -and @($acceptanceStatus.errors).Count -gt 0) {
        "inspect_prospective_acceptance_errors"
    }
    elseif ($null -ne $collectionClosure -and -not $candidateBlindTruthReady) {
        "inspect_closed_cohort_truth_state"
    }
    elseif ($null -ne $collectionClosure -and -not $scoreCoverageComplete) {
        "score_closed_prospective_cohort_once"
    }
    elseif ($null -ne $collectionClosure -and -not $linkageComplete) {
        "complete_hash_bound_wrong_person_review"
    }
    elseif ($acceptancePassed) {
        "prospective_acceptance_passed"
    }
    elseif ($acceptanceFailed) {
        "prospective_acceptance_failed"
    }
    elseif ($null -ne $collectionClosure -and $linkageComplete -and -not $acceptanceComplete) {
        "inspect_prospective_acceptance_status"
    }
    elseif ([int]$prospectiveSummary.preserved_unselected_session_count -gt 0) {
        "scout_preserved_audits_for_positive_truth"
    }
    elseif ($null -ne $idleCleanup.next_item) {
        [string]$idleCleanup.next_action
    }
    elseif (
        $scheduledOpenHealthy -and
        $null -ne $livePolicy.live.PSObject.Properties["current_time_in_scope"] -and
        -not [bool]$livePolicy.live.current_time_in_scope
    ) {
        "wait_for_next_in_scope_validation_window"
    }
    elseif ($scheduledOpenHealthy) {
        "continue_candidate_blind_collection_and_review"
    }
    else {
        "inspect_anonymous_prospective_state"
    }
    $nextCommand = if ($nextAction -eq "close_cohort_at_candidate_blind_truth_target") {
        ".\dev.ps1 validate pilot-passage close-at-truth-target"
    }
    elseif ($nextAction -eq "inspect_frozen_prospective_chain_errors") {
        ".\dev.ps1 validate pilot-passage prospective-status"
    }
    elseif ($nextAction -eq "score_closed_prospective_cohort_once") {
        ".\dev.ps1 validate pilot-passage score-prospective"
    }
    elseif ($nextAction -eq "complete_hash_bound_wrong_person_review") {
        ".\dev.ps1 validate pilot-passage prepare-linkage-review"
    }
    elseif ($nextAction -in @("inspect_prospective_acceptance_errors", "inspect_prospective_acceptance_status")) {
        ".\dev.ps1 validate pilot-passage acceptance-status -Compact"
    }
    elseif ($nextAction -eq "preserve_completed_validation_audits") {
        ".\dev.ps1 validate pilot-passage cycle -Compact"
    }
    elseif ($nextAction -eq "scout_preserved_audits_for_positive_truth") {
        ".\dev.ps1 validate pilot-passage cycle -Compact"
    }
    elseif (
        $nextAction -eq [string]$idleCleanup.next_action -and
        $null -ne $idleCleanup.next_item
    ) {
        [string]$idleCleanup.next_item.command
    }
    elseif ($nextAction -eq "continue_candidate_blind_collection_and_review") {
        ".\dev.ps1 validate pilot-passage cycle -Compact"
    }
    elseif ($nextAction -eq "wait_for_next_in_scope_validation_window") {
        ".\dev.ps1 validate pilot-passage cycle -Compact"
    }
    elseif ($nextAction -in @("prospective_acceptance_passed", "prospective_acceptance_failed")) {
        $null
    }
    else {
        $null
    }
    $nextStep = Get-PilotStatusNextStep -NextAction $nextAction -NextCommand $nextCommand -ScheduleProjection $scheduleProjection

    $status = [pscustomobject]@{
        schema_version = 2
        mode = "pilot-passage-status"
        read_only = $true
        active_policy = [pscustomobject]@{
            path = $policyPath
            sha256 = [string]$activePolicy.sha256
            policy_id = [string]$policyJson.policy_id
            policy_family = [string]$policyJson.policy_family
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
            input_qualification_supported = [bool]$livePolicy.live.input_qualification_supported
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
            mismatches = @($livePolicy.mismatches)
        }
        live_runtime = [pscustomobject]@{
            status_age_seconds = $runtime.status_age_seconds
            engine_state = [string]$runtime.engine.state
            passage_enabled = [bool]$runtime.passage.enabled
            mode = [string]$runtime.passage.mode
            candidate_id = [string]$runtime.passage.candidate_id
            model_sha256 = [string]$runtime.passage.model_sha256
            matches_deployed_production_binding = $runtimeBindingMatchesProduction
            inside_signal = $runtime.streams.A.detector_signal
            outside_signal = $runtime.streams.B.detector_signal
            inside_processed_fps_2s = $runtime.streams.A.processed_fps_2s
            outside_processed_fps_2s = $runtime.streams.B.processed_fps_2s
        }
        remote_audits = [pscustomobject]@{
            completed_session_count = [int]$inbox.summary.complete_session_count
            latest_completed_session_id = $latestCompletedSessionId
        }
        preservation = [pscustomobject]@{
            covered_completed_session_count = [int]$preservation.summary.covered_complete_session_count
            uncovered_completed_session_count = [int]$preservation.summary.new_session_count
            fetch_backlog_session_count = [int]$preservation.summary.new_fetch_session_count
            acquisition_fault_backlog_session_count = [int]$preservation.summary.new_acquisition_fault_session_count
            uncovered_session_ids = @($preservation.new_session_ids)
        }
        collection_closure = $collectionClosure
        audit_opportunities = [pscustomobject]@{
            valid = [bool]$opportunityStatus.valid
            scheduled_opportunity_count = [int]$opportunityStatus.summary.scheduled_opportunity_count
            ledger_explained_opportunity_count = [int]$opportunityStatus.summary.ledger_explained_opportunity_count
            ledger_gap_count = [int]$opportunityStatus.summary.ledger_gap_count
            input_usable_count = [int]$opportunityStatus.summary.input_usable_count
            input_unavailable_count = [int]$opportunityStatus.summary.input_unavailable_count
            input_unknown_count = [int]$opportunityStatus.summary.input_unknown_count
            recording_started_count = [int]$opportunityStatus.summary.recording_started_count
            operational_missed_count = [int]$opportunityStatus.summary.operational_missed_count
            errors = @($opportunityStatus.errors)
        }
        prospective_evidence = [pscustomobject]@{
            selected_session_count = [int]$prospectiveSummary.selected_session_count
            preserved_unselected_session_count = [int]$prospectiveSummary.preserved_unselected_session_count
            frozen_truth_crossings = [int]$prospectiveSummary.frozen_truth_crossings
            truth_crossing_target = [int]$prospectiveSummary.truth_crossing_target
            truth_crossings_remaining = [int]$prospectiveSummary.truth_crossings_remaining
            truth_target_reached = $truthTargetReached
            truth_cutoff_session_id = [string]$prospectiveSummary.truth_cutoff_session_id
            candidate_blind_truth_ready_for_scoring = $candidateBlindTruthReady
            candidate_score_artifact_count = $candidateScoreCount
            chain_error_count = [int]$prospectiveSummary.chain_error_count
            stopping_contract_error_count = [int]$prospectiveSummary.stopping_contract_error_count
            acceptance_error_budget = $prospective.acceptance_error_budget
        }
        work_queue = [pscustomobject]@{
            positive_discovery = [pscustomobject]@{
                purpose = "find camera-visible crossings quickly before the fixed truth target; navigation only"
                preserved_unselected_session_count = [int]$prospectiveSummary.preserved_unselected_session_count
                command = ".\dev.ps1 validate pilot-passage prospective-scout"
                can_run_before_chronology_cleanup = -not $truthTargetReached
            }
            chronology_cleanup = [pscustomobject]@{
                purpose = "mandatory exhaustive camera-only debt that must be resolved through the eventual cutoff"
                candidate_count = [int]$idleCleanup.candidate_count
                next_item = $idleCleanup.next_item
                command = if ($null -ne $idleCleanup.next_item) { [string]$idleCleanup.next_item.command } else { $null }
            }
        }
        idle_truth_cleanup = $idleCleanup
        prospective_acceptance = [pscustomobject]@{
            complete = [bool]$acceptanceStatus.acceptance_complete
            pass = $acceptanceStatus.pass
            score = $acceptanceStatus.score
            checks = $acceptanceStatus.acceptance_checks
            errors = @($acceptanceStatus.errors)
        }
        gates = [pscustomobject]@{
            frozen_chain_healthy = $chainHealthy
            all_currently_closed_remote_audits_frozen = $remoteClosedCovered
            live_audit_idle = -not [bool]$livePolicy.live.validation_audit_active
            live_policy_conformant = [bool]$livePolicy.conformant
            truth_target_pause_healthy = $truthTargetPauseHealthy
            closed_cohort_pause_healthy = $closedCohortPauseHealthy
            retired_cohort_pause_healthy = $false
            collection_state_healthy = $collectionStateHealthy
            live_runtime_matches_production_binding = $runtimeBindingMatchesProduction
            live_inference_schedule_matches_policy = $true
            live_candidate_transfer_authorized = $true
            input_qualified_collector_supported = [bool]$livePolicy.live.input_qualification_supported
            opportunity_ledger_valid = [bool]$opportunityStatus.valid
            production_passage_enabled = $productionPassageEnabled
            prospective_truth_target_reached = $truthTargetReached
            candidate_blind_truth_ready_for_scoring = $candidateBlindTruthReady
        }
        gate_notes = [pscustomobject]@{
            live_inference_schedule_matches_policy = "not applicable to the track-sequence pilot"
            live_candidate_transfer_authorized = "candidate checkpoint is directly hash-bound by this policy"
        }
        next_action = $nextAction
        next_command = $nextCommand
        next_step = $nextStep
    }

    if ($Compact) {
        [pscustomobject]@{
            schema_version = 2
            mode = "pilot-passage-status-compact"
            read_only = $true
            collection_state = $collectionState
            audit_active = [bool]$livePolicy.live.validation_audit_active
            audit_interval_seconds = [double]$livePolicy.live.interval_seconds
            next_in_scope_audit = [pscustomobject]@{
                current_time_in_scope = [bool]$livePolicy.live.current_time_in_scope
                exact_under_current_phase = [bool]$scheduleProjection.exact_under_current_phase
                state = $scheduleProjection.state
                projected_start_local = $scheduleProjection.projected_start_local
                projected_end_local = $scheduleProjection.projected_end_local
                seconds_until_start_at_snapshot = $scheduleProjection.seconds_until_start_at_snapshot
            }
            readiness = [pscustomobject]@{
                recorder_health_allowed = [bool]$livePolicy.live.health_allowed
                clock_synchronized = [bool]$livePolicy.live.clock.ntp_synchronized
                schedule_persisted = [bool]$livePolicy.live.schedule_persisted
                disk_free_gib = [math]::Round($diskFreeGiB, 2)
                storage_headroom = [pscustomobject]@{
                    basis = [string]$policyCapacity.storage_estimate.basis
                    recent_session_count = [int]$policyCapacity.storage_estimate.observation.selection.selected_session_count
                    observed_mean_mib_per_audit = [double]$policyCapacity.storage_estimate.observation.observation.mean_media_mib_per_audit
                    projected_gib_per_active_weekday_upper_bound = [math]::Round($projectedGiBPerActiveWeekdayUpperBound, 3)
                    free_active_weekday_equivalents_lower_bound = if ($null -eq $freeActiveWeekdayEquivalentsLowerBound) {
                        $null
                    } else { [math]::Round([double]$freeActiveWeekdayEquivalentsLowerBound, 1) }
                    one_active_weekday_headroom = (
                        $projectedGiBPerActiveWeekdayUpperBound -gt 0.0 -and
                        $diskFreeGiB -ge $projectedGiBPerActiveWeekdayUpperBound
                    )
                }
                writer_drops = [int]$livePolicy.live.writer_drops
                last_error = $livePolicy.live.last_error
            }
            active_prospective_policy = $true
            policy = [pscustomobject]@{
                id = [string]$policyJson.policy_id
                sha256 = [string]$activePolicy.sha256
            }
            production = [pscustomobject]@{
                engine_state = [string]$runtime.engine.state
                passage_enabled = [bool]$runtime.passage.enabled
                passage_mode = [string]$runtime.passage.mode
                candidate_id = [string]$runtime.passage.candidate_id
                model_sha256 = [string]$runtime.passage.model_sha256
                matches_policy = $runtimeBindingMatchesProduction
                learned_body_reid_enabled = [bool]$productionConfig.body_reid.enabled
                inside_processed_fps_2s = $runtime.streams.A.processed_fps_2s
                outside_processed_fps_2s = $runtime.streams.B.processed_fps_2s
            }
            evidence = [pscustomobject]@{
                completed_audits = [int]$inbox.summary.complete_session_count
                uncovered_completed_audits = [int]$preservation.summary.new_session_count
                cohort_selected_sessions = [int]$prospectiveSummary.selected_session_count
                acquisition_fault_sessions = [int]$prospectiveSummary.acquisition_fault_session_count
                acquisition_safe_sessions = [int]$prospectiveSummary.acquisition_fault_free_session_count
                exhaustive_truth_sessions = [int]$prospectiveSummary.exhaustive_truth_session_count
                missing_exhaustive_truth_sessions = @($prospectiveSummary.missing_exhaustive_truth_session_ids).Count
                frozen_truth_crossings = [int]$prospectiveSummary.frozen_truth_crossings
                truth_crossing_target = [int]$prospectiveSummary.truth_crossing_target
                truth_crossings_remaining = [int]$prospectiveSummary.truth_crossings_remaining
                candidate_output_consulted = [bool]$prospective.acceptance_error_budget.current_frozen_truth.candidate_output_consulted
                frozen_chain_healthy = $chainHealthy
                chain_error_count = [int]$prospectiveSummary.chain_error_count
                stopping_contract_error_count = [int]$prospectiveSummary.stopping_contract_error_count
                opportunity_ledger_valid = [bool]$opportunityStatus.valid
                cohort_opportunities = [int]$opportunityStatus.summary.scheduled_opportunity_count
            }
            work_queue = [pscustomobject]@{
                positive_discovery = [pscustomobject]@{
                    preserved_unselected_sessions = [int]$prospectiveSummary.preserved_unselected_session_count
                    command = ".\dev.ps1 validate pilot-passage prospective-scout"
                }
                chronology_cleanup = [pscustomobject]@{
                    pending_sessions = [int]$idleCleanup.candidate_count
                    next_session_id = if ($null -ne $idleCleanup.next_item) { [string]$idleCleanup.next_item.session_id } else { "" }
                    command = if ($null -ne $idleCleanup.next_item) { [string]$idleCleanup.next_item.command } else { $null }
                }
            }
            state_healthy = $collectionStateHealthy
            next_action = $nextAction
            next_command = $nextCommand
            next_step = $nextStep
        } | ConvertTo-Json -Depth 8
    }
    else {
        $status | ConvertTo-Json -Depth 10
    }
    exit 0
}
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

    $scheduleProjection = Get-PilotAuditScheduleProjection -LivePolicy $livePolicy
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
    $nextAction = "inspect_frozen_prospective_chain_errors"
    $nextCommand = ".\dev.ps1 validate pilot-passage prospective-status"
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
    $nextCommand = ".\dev.ps1 validate pilot-passage cycle -Compact"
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
    $nextCommand = ".\dev.ps1 validate pilot-passage prepare-linkage-review"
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
    $nextCommand = ".\dev.ps1 validate pilot-passage cycle -Compact"
}
$nextStep = Get-PilotStatusNextStep -NextAction $nextAction -NextCommand $nextCommand -ScheduleProjection $scheduleProjection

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
    next_step = $nextStep
}

if ($Compact) {
    [pscustomobject]@{
        schema_version = 1
        mode = "pilot-passage-status-compact"
        read_only = $true
        collection_state = $collectionState
        audit_active = [bool]$livePolicy.live.validation_audit_active
        audit_interval_seconds = [double]$livePolicy.live.interval_seconds
        next_in_scope_audit = [pscustomobject]@{
            current_time_in_scope = [bool]$livePolicy.live.current_time_in_scope
            exact_under_current_phase = [bool]$scheduleProjection.exact_under_current_phase
            state = $scheduleProjection.state
            projected_start_local = $scheduleProjection.projected_start_local
            projected_end_local = $scheduleProjection.projected_end_local
            seconds_until_start_at_snapshot = $scheduleProjection.seconds_until_start_at_snapshot
        }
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
        next_step = $nextStep
    } | ConvertTo-Json -Depth 6
}
else {
    $status | ConvertTo-Json -Depth 9
}
