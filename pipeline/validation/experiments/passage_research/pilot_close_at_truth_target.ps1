<#
.SYNOPSIS
Guardedly stop prospective audit collection once the candidate-blind truth target is reached.

.DESCRIPTION
This is the guarded transaction for the active Passage pilot stopping rule. It does not
open candidate output. Once the raw frozen camera-only positive count reaches
the fixed target, it can pause collection immediately even when earlier quiet
audits still need exhaustive review. Those earlier audits can only move the
exact first target-reaching cutoff earlier, so continued collection would add
review debt without strengthening the stopping decision. Rerunning this command
after chronological cleanup freezes the exact cohort closure.

Before changing the recorder it verifies the active frozen policy, evidence
chain, runtime binding, inference schedule, opportunity ledger, and preservation
state. If an audit is active it waits for that audit to finish rather than
truncating it. Later already-recorded audits remain preserved and are excluded
once the exact cutoff is frozen.

The passage engine is never restarted. Once the recorder has been paused, any
later failure stays fail-closed with audits paused and requires investigation.
#>
param(
    [switch]$PlanOnly,
    [switch]$Compact,

    [ValidateRange(0, 900)]
    [int]$WaitSeconds = 360
)

$ErrorActionPreference = "Stop"

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..\..\..")).Path
$python = Join-Path $repoRoot ".venv\Scripts\python.exe"
$policyHelper = Join-Path $PSScriptRoot "pilot_policy.ps1"
$statusScript = Join-Path $PSScriptRoot "pilot_status.ps1"
$transferScript = Join-Path $PSScriptRoot "pilot_recording_transfer.ps1"
$preserveScript = Join-Path $PSScriptRoot "pilot_audit_preserve.ps1"
$jetsonHelper = Join-Path $repoRoot "jetson\deploy\jetson.ps1"
$frozenDir = Join-Path $PSScriptRoot "frozen"
$harnessModule = "pipeline.validation.experiments.passage_research.pilot_auto_passage_harness"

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

function Get-ClosePlan {
    param([Parameter(Mandatory = $true)][string]$PolicyPath)
    return Invoke-JsonNative -Command $python -Arguments @(
        "-m", $harnessModule,
        "prospective-close-plan",
        "--frozen-dir", $frozenDir,
        "--policy", $PolicyPath
    ) -FailureMessage "Prospective truth-target close preflight failed"
}

function Get-OperatorStatus {
    return Invoke-JsonNative -Command "powershell" -Arguments @(
        "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $statusScript
    ) -FailureMessage "Pilot passage status failed"
}

function Get-LivePreflightErrors {
    param(
        [Parameter(Mandatory = $true)]$Status,
        [Parameter(Mandatory = $true)][switch]$AllowActiveAudit
    )
    $errors = [System.Collections.Generic.List[string]]::new()
    if (-not [bool]$Status.gates.frozen_chain_healthy) { $errors.Add("frozen evidence chain is unhealthy") }
    if (-not [bool]$Status.gates.live_runtime_matches_production_binding) { $errors.Add("live runtime binding drifted") }
    if (-not [bool]$Status.gates.live_inference_schedule_matches_policy) { $errors.Add("live inference schedule drifted") }
    if (-not [bool]$Status.gates.live_candidate_transfer_authorized) { $errors.Add("live candidate is not transfer-authorized") }
    if (-not [bool]$Status.gates.input_qualified_collector_supported) { $errors.Add("input-qualified collector is not active") }
    if (-not [bool]$Status.gates.opportunity_ledger_valid) { $errors.Add("opportunity ledger is invalid") }
    if ([int]$Status.audit_opportunities.ledger_gap_count -ne 0) { $errors.Add("opportunity ledger has gaps") }
    if (-not [bool]$Status.live_policy.operational_conformant) { $errors.Add("live recorder collection state is not a healthy scheduled or truth-target pause") }
    if ([int]$Status.preservation.uncovered_completed_session_count -ne 0) { $errors.Add("completed audits are not fully preserved") }
    if (-not $AllowActiveAudit -and [bool]$Status.live_policy.validation_audit_active) { $errors.Add("a validation audit is active") }
    return @($errors)
}

function Assert-LivePreflight {
    param(
        [Parameter(Mandatory = $true)]$Status,
        [Parameter(Mandatory = $true)][switch]$AllowActiveAudit
    )
    $errors = @(Get-LivePreflightErrors -Status $Status -AllowActiveAudit:$AllowActiveAudit)
    if ($errors.Count) {
        throw "Truth-target close live preflight failed: $($errors -join '; ')"
    }
}

if (-not (Test-Path -LiteralPath $python -PathType Leaf)) { throw "Python virtual environment is missing: $python" }
foreach ($required in @($policyHelper, $statusScript, $transferScript, $preserveScript, $jetsonHelper)) {
    if (-not (Test-Path -LiteralPath $required -PathType Leaf)) { throw "Required close helper is missing: $required" }
}

. $policyHelper
$activePolicy = Get-PilotActiveProspectivePolicy -RepoRoot $repoRoot
$policyPath = [string]$activePolicy.path
$policy = Get-Content -LiteralPath $policyPath -Raw -Encoding UTF8 | ConvertFrom-Json

$closePlan = Get-ClosePlan -PolicyPath $policyPath
$status = Get-OperatorStatus

if ($PlanOnly) {
    $livePreflightErrors = @(Get-LivePreflightErrors -Status $status -AllowActiveAudit)
    $livePreflightReady = $livePreflightErrors.Count -eq 0
    if ($Compact) {
        [pscustomobject]@{
            schema_version = 1
            mode = "pilot-passage-close-at-truth-target-compact"
            plan_only = $true
            candidate_output_opened = $false
            eligible_to_pause = [bool]([bool]$closePlan.ready_to_pause_for_truth_cleanup -and $livePreflightReady)
            eligible_to_close = [bool]([bool]$closePlan.ready_to_pause_and_close -and $livePreflightReady)
            already_closed_at_target = [bool]$closePlan.already_closed_at_target
            truth = [pscustomobject]@{
                frozen_crossings = [int]$closePlan.truth.frozen_crossings
                target = [int]$closePlan.truth.target
                candidate_cutoff_session_id = [string]$closePlan.truth.candidate_cutoff_session_id
                cutoff_session_id = [string]$closePlan.truth.cutoff_session_id
            }
            cleanup = [pscustomobject]@{
                required = [bool]$closePlan.truth_cleanup.required
                unresolved_session_count = @($closePlan.truth_cleanup.unresolved_session_ids).Count
                next_item = $closePlan.truth_cleanup.next_item
            }
            live_preflight_ready = $livePreflightReady
            live_preflight_errors = $livePreflightErrors
            errors = @($closePlan.errors)
            next_action = if (-not $livePreflightReady) {
                "repair_live_preflight"
            } elseif (-not [bool]$closePlan.ready_to_pause_for_truth_cleanup) {
                "continue_candidate_blind_collection_and_review"
            } elseif (-not [bool]$closePlan.ready_to_pause_and_close) {
                "pause_collection_then_resolve_truth_cleanup"
            } elseif ([bool]$closePlan.already_closed_at_target) {
                "score_closed_prospective_cohort_once"
            } else {
                "pause_and_close_at_truth_target"
            }
        } | ConvertTo-Json -Depth 8
        exit 0
    }
    [pscustomobject]@{
        schema_version = 1
        mode = "pilot-passage-close-at-truth-target"
        plan_only = $true
        eligible = [bool]([bool]$closePlan.ready_to_pause_for_truth_cleanup -and $livePreflightReady)
        eligible_to_pause = [bool]([bool]$closePlan.ready_to_pause_for_truth_cleanup -and $livePreflightReady)
        eligible_to_close = [bool]([bool]$closePlan.ready_to_pause_and_close -and $livePreflightReady)
        truth_target_ready_to_pause = [bool]$closePlan.ready_to_pause_for_truth_cleanup
        live_preflight_ready = $livePreflightReady
        live_preflight_errors = $livePreflightErrors
        already_closed_at_target = [bool]$closePlan.already_closed_at_target
        close_plan = $closePlan
        live = [pscustomobject]@{
            policy_conformant = [bool]$status.live_policy.conformant
            operational_conformant = [bool]$status.live_policy.operational_conformant
            collection_state = [string]$status.live_policy.collection_state
            validation_audit_active = [bool]$status.live_policy.validation_audit_active
            all_closed_audits_preserved = [bool]$status.gates.all_currently_closed_remote_audits_frozen
            runtime_binding_matches = [bool]$status.gates.live_runtime_matches_production_binding
            inference_schedule_matches = [bool]$status.gates.live_inference_schedule_matches_policy
            opportunity_ledger_valid = [bool]$status.gates.opportunity_ledger_valid
        }
    } | ConvertTo-Json -Depth 12
    exit 0
}
if ($Compact) {
    throw "-Compact is supported only with -PlanOnly for close-at-truth-target."
}

if ([bool]$closePlan.already_closed_at_target) {
    [pscustomobject]@{
        schema_version = 1
        mode = "pilot-passage-close-at-truth-target"
        changed = $false
        already_closed_at_target = $true
        closure = $closePlan.existing_closure
    } | ConvertTo-Json -Depth 10
    exit 0
}
if (-not [bool]$closePlan.ready_to_pause_for_truth_cleanup) {
    throw "Candidate-blind truth target is not ready to pause: $(@($closePlan.pause_errors) -join '; ')"
}

# Preserve anything already complete before the first live guard. This never
# opens candidate output and keeps the all-clock denominator durable.
$prePreservation = Invoke-JsonNative -Command "powershell" -Arguments @(
    "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $preserveScript
) -FailureMessage "Pre-close audit preservation failed"
$status = Get-OperatorStatus
Assert-LivePreflight -Status $status -AllowActiveAudit
$alreadyPausedAtTruthTarget = [string]$status.live_policy.collection_state -eq "paused_truth_target"
$paused = $alreadyPausedAtTruthTarget
$pauseChanged = $false

# If an independently scheduled audit is already in progress, let it finish.
# It began before we learned the truth cutoff and must not be truncated. It will
# be preserved after the pause but excluded by the frozen cutoff.
$deadline = [DateTime]::UtcNow.AddSeconds($WaitSeconds)
if (-not $alreadyPausedAtTruthTarget) {
    while ([bool]$status.live_policy.validation_audit_active) {
        if ([DateTime]::UtcNow -ge $deadline) {
            throw "Timed out waiting for the active validation audit to finish before truth-target pause."
        }
        Start-Sleep -Seconds 5
        $status = Get-OperatorStatus
        Assert-LivePreflight -Status $status -AllowActiveAudit
    }

    # The recorder helper itself rechecks audit_active immediately before changing
    # state, preserves audit counters/deadline semantics, and verifies the passage
    # engine PID/restart count did not change.
    $pauseOutput = @(& powershell -NoProfile -ExecutionPolicy Bypass -File $jetsonHelper recorder-audit-policy pause)
    if ($LASTEXITCODE -ne 0) {
        $detail = ($pauseOutput | ForEach-Object { [string]$_ }) -join "`n"
        $detailSuffix = if ($detail) { " Output: $detail" } else { "" }
        throw "Recorder audit pause failed. No closure was written.$detailSuffix"
    }
    $paused = $true
    $pauseChanged = $true
}

try {
    # Freeze any audit that completed while we were waiting. Later-than-cutoff
    # captures stay outside the cohort but remain accounted for and recoverable.
    $postPreservation = Invoke-JsonNative -Command "powershell" -Arguments @(
        "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $preserveScript
    ) -FailureMessage "Post-pause audit preservation failed"
    $preservationCheck = Invoke-JsonNative -Command "powershell" -Arguments @(
        "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $preserveScript, "-PlanOnly"
    ) -FailureMessage "Post-pause preservation verification failed"
    if ([int]$preservationCheck.summary.new_session_count -ne 0) {
        throw "Post-pause preservation still has uncovered completed audits."
    }

    $livePolicy = Invoke-JsonNative -Command "powershell" -Arguments @(
        "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $transferScript,
        "policy-status", "-Policy", $policyPath
    ) -FailureMessage "Paused recorder policy verification failed"
    if (
        [double]$livePolicy.live.interval_seconds -ne 0.0 -or
        [bool]$livePolicy.live.validation_audit_active -or
        -not [bool]$livePolicy.live.schedule_persisted
    ) {
        throw "Recorder is not in the required durable paused-audit state."
    }

    $runtimeEnvelope = Invoke-JsonNative -Command "powershell" -Arguments @(
        "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $transferScript,
        "runtime-status"
    ) -FailureMessage "Post-pause runtime verification failed"
    $runtime = $runtimeEnvelope.runtime
    $expectedBinding = $policy.runtime_contract.expected_binding
    foreach ($key in @("mode", "candidate_id", "profile_sha256")) {
        if ([string]$runtime.passage.$key -ne [string]$expectedBinding.$key) {
            throw "Runtime binding drifted during close ($key)."
        }
    }
    if (-not [bool]$runtime.production_binding.matches) {
        throw "Runtime no longer matches the deployed production binding."
    }

    $opportunitySnapshot = Invoke-JsonNative -Command "powershell" -Arguments @(
        "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $transferScript,
        "opportunities"
    ) -FailureMessage "Post-pause opportunity snapshot failed"
    $tempOpportunity = Join-Path ([System.IO.Path]::GetTempPath()) "smartcampus-close-opportunities-$PID-$([guid]::NewGuid().ToString('N')).json"
    try {
        $opportunitySnapshot | ConvertTo-Json -Depth 12 | Set-Content -LiteralPath $tempOpportunity -Encoding UTF8
        $opportunityStatus = Invoke-JsonNative -Command $python -Arguments @(
            "-m", $harnessModule,
            "audit-opportunity-status",
            "--snapshot", $tempOpportunity,
            "--policy", $policyPath
        ) -FailureMessage "Post-pause opportunity verification failed"
    }
    finally {
        Remove-Item -LiteralPath $tempOpportunity -Force -ErrorAction SilentlyContinue
    }
    if (-not [bool]$opportunityStatus.valid -or [int]$opportunityStatus.summary.ledger_gap_count -ne 0) {
        throw "Opportunity ledger is not valid after pausing collection."
    }

    $closePlanAfterPause = Get-ClosePlan -PolicyPath $policyPath
    if (-not [bool]$closePlanAfterPause.ready_to_pause_for_truth_cleanup) {
        throw "Frozen evidence changed during truth-target pause: $(@($closePlanAfterPause.pause_errors) -join '; ')"
    }

    # Raw target reached, but the exact first target-reaching audit is not yet
    # chronologically resolved. Stay durably paused and return the finite cleanup
    # queue. Candidate output remains closed throughout this phase.
    if (-not [bool]$closePlanAfterPause.ready_to_pause_and_close) {
        $postStatus = Get-OperatorStatus
        if (-not [bool]$postStatus.gates.truth_target_pause_healthy) {
            throw "Recorder is paused at the truth target, but postflight does not recognize a healthy truth-target pause."
        }
        $cleanupItems = @($closePlanAfterPause.truth_cleanup.items)
        $nextCleanupItem = $closePlanAfterPause.truth_cleanup.next_item
        [pscustomobject]@{
            schema_version = 1
            mode = "pilot-passage-truth-target-cleanup"
            changed = [bool](
                $pauseChanged -or
                [bool]$prePreservation.changed -or
                [bool]$postPreservation.changed
            )
            paused = $true
            closure_frozen = $false
            candidate_cutoff_session_id = [string]$closePlanAfterPause.truth.candidate_cutoff_session_id
            truth = $closePlanAfterPause.truth
            truth_cleanup = $closePlanAfterPause.truth_cleanup
            opportunity_status = $opportunityStatus
            post_status = [pscustomobject]@{
                collection_state = [string]$postStatus.live_policy.collection_state
                truth_target_pause_healthy = [bool]$postStatus.gates.truth_target_pause_healthy
                candidate_blind_truth_ready_for_scoring = [bool]$postStatus.gates.candidate_blind_truth_ready_for_scoring
            }
            next_action = if ($null -ne $nextCleanupItem) {
                [string]$nextCleanupItem.command
            } else {
                ".\dev.ps1 validate pilot-passage close-at-truth-target"
            }
        } | ConvertTo-Json -Depth 14
        exit 0
    }

    if (
        [bool]$closePlan.ready_to_pause_and_close -and
        [string]$closePlanAfterPause.truth.cutoff_session_id -ne [string]$closePlan.truth.cutoff_session_id
    ) {
        throw "Truth cutoff changed during close transaction."
    }

    $cutoffSessionId = [string]$closePlanAfterPause.truth.cutoff_session_id
    if ($cutoffSessionId -notmatch '^(\d{8})_(\d{6})_[A-Za-z0-9]+$') {
        throw "Cannot derive closure artifact name from cutoff session: $cutoffSessionId"
    }
    $stamp = "$($Matches[1])_$($Matches[2])"
    $closurePath = Join-Path $frozenDir "prospective_collection_closure_${stamp}_truth_target_v1.json"
    $preservationPath = [string]$closePlanAfterPause.cutoff_preservation.path
    $preservationSha = (Get-FileHash -LiteralPath $preservationPath -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($preservationSha -ne [string]$closePlanAfterPause.cutoff_preservation.sha256) {
        throw "Cutoff preservation artifact changed before closure freeze."
    }

    $closure = Invoke-JsonNative -Command $python -Arguments @(
        "-m", $harnessModule,
        "freeze-prospective-collection-closure",
        "--policy", $policyPath,
        "--preservation", $preservationPath,
        "--last-session-id", $cutoffSessionId,
        "--output", $closurePath,
        "--reason", "candidate_blind_truth_crossing_target_reached"
    ) -FailureMessage "Prospective truth-target closure freeze failed"

    $postStatus = Get-OperatorStatus
    if (-not [bool]$postStatus.gates.closed_cohort_pause_healthy) {
        throw "Closure was written but postflight does not recognize a healthy paused closed cohort."
    }
    if ([string]$postStatus.collection_closure.last_included_session_id -ne $cutoffSessionId) {
        throw "Postflight closure cutoff does not match the frozen truth target."
    }

    $acceptanceStatus = Invoke-JsonNative -Command $python -Arguments @(
        "-m", $harnessModule,
        "prospective-acceptance-status",
        "--frozen-dir", $frozenDir,
        "--policy", $policyPath
    ) -FailureMessage "Post-close prospective acceptance status failed"

    [pscustomobject]@{
        schema_version = 1
        mode = "pilot-passage-close-at-truth-target"
        changed = $true
        paused = $true
        cutoff_session_id = $cutoffSessionId
        closure = $closure
        later_preserved_session_ids = @($closePlanAfterPause.later_preserved_session_ids)
        opportunity_status = $opportunityStatus
        post_status = [pscustomobject]@{
            collection_state = [string]$postStatus.live_policy.collection_state
            closed_cohort_pause_healthy = [bool]$postStatus.gates.closed_cohort_pause_healthy
            candidate_blind_truth_ready_for_scoring = [bool]$postStatus.gates.candidate_blind_truth_ready_for_scoring
        }
        acceptance = [pscustomobject]@{
            complete = [bool]$acceptanceStatus.acceptance_complete
            pass = $acceptanceStatus.pass
            missing_score_session_ids = @($acceptanceStatus.score_coverage.missing_session_ids)
            linkage_complete = [bool]$acceptanceStatus.linkage_review.complete
        }
    } | ConvertTo-Json -Depth 12
}
catch {
    if ($paused) {
        Write-Warning "Truth target was reached and audits are paused. The close transaction failed after pause, so collection remains fail-closed."
    }
    throw
}
