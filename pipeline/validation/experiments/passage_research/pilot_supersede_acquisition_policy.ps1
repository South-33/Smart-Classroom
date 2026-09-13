<#
.SYNOPSIS
Guardedly supersede an open V32 acquisition policy before its truth target.

.DESCRIPTION
This transaction keeps candidate output closed while moving the installed-camera
pilot to a new recorder acquisition regime. It preserves every completed audit,
lets an in-progress audit finish, pauses only the recorder audit schedule,
freezes the old cohort, deploys only the policy-bound automatic recorder,
freezes a successor policy at the paused opportunity boundary, and activates it
through the existing guarded policy activation transaction.

Any failure after the recorder is paused is fail-closed. The passage engine is
never intentionally restarted by this script.
#>
param(
    [switch]$PlanOnly,

    [string]$SuccessorPolicyId = "sep11_v32_class_hours_300s_301s_480x270_input_qualified_prospective_policy_v2",

    [ValidateRange(0, 900)]
    [int]$WaitSeconds = 360,

    [ValidateRange(1, 4096)]
    [int]$OutputWidth = 480,

    [ValidateRange(1, 4096)]
    [int]$OutputHeight = 270,

    [ValidateRange(1, 3600)]
    [double]$DurationSeconds = 300.0,

    [ValidateRange(1, 3600)]
    [double]$IntervalSeconds = 301.0,

    [ValidateRange(0, 3600)]
    [double]$JitterSeconds = 0.0,

    [ValidateRange(-720, 840)]
    [int]$LocalUtcOffsetMinutes = 420,

    [ValidateSet(1, 2, 3, 4, 5, 6, 7)]
    [int[]]$IsoWeekday = @(1, 2, 3, 4, 5),

    [string[]]$LocalTimeWindow = @("08:00-11:00", "14:00-17:00")
)

$ErrorActionPreference = "Stop"

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..\..\..")).Path
$python = Join-Path $repoRoot ".venv\Scripts\python.exe"
$policyHelper = Join-Path $PSScriptRoot "pilot_policy.ps1"
$statusScript = Join-Path $PSScriptRoot "pilot_status.ps1"
$transferScript = Join-Path $PSScriptRoot "pilot_recording_transfer.ps1"
$preserveScript = Join-Path $PSScriptRoot "pilot_audit_preserve.ps1"
$activateScript = Join-Path $PSScriptRoot "pilot_activate_policy.ps1"
$jetsonHelper = Join-Path $repoRoot "jetson\deploy\jetson.ps1"
$frozenDir = Join-Path $PSScriptRoot "frozen"
$collectorRelativePath = "pipeline/src/smartcampus/runtime/automatic_recording.py"
$collectorPath = Join-Path $repoRoot $collectorRelativePath
$harnessModule = "pipeline.validation.experiments.passage_research.pilot_auto_passage_harness"
$successorPolicyId = $SuccessorPolicyId.Trim()
if (-not $successorPolicyId) {
    throw "SuccessorPolicyId cannot be empty."
}
$successorPolicyPath = Join-Path $frozenDir "$successorPolicyId.json"

if ($DurationSeconds -ne 300.0 -or $IntervalSeconds -ne 301.0 -or $JitterSeconds -ne 0.0) {
    throw "This frozen V32 transition is restricted to duration=300, interval=301, jitter=0."
}
if ($OutputWidth -ne 480 -or $OutputHeight -ne 270) {
    throw "This frozen V32 transition is restricted to full-frame saved validation media at 480x270."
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

function Get-OperatorStatus {
    return Invoke-JsonNative -Command "powershell" -Arguments @(
        "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $statusScript
    ) -FailureMessage "Pilot passage status failed"
}

function Get-SupersessionPlan {
    param([Parameter(Mandatory = $true)][string]$PolicyPath)
    return Invoke-JsonNative -Command $python -Arguments @(
        "-m", $harnessModule,
        "prospective-supersession-plan",
        "--frozen-dir", $frozenDir,
        "--policy", $PolicyPath
    ) -FailureMessage "Prospective acquisition supersession preflight failed"
}

function Get-TransferJson {
    param(
        [Parameter(Mandatory = $true)][string]$Mode,
        [string]$PolicyPath
    )
    $args = @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $transferScript, $Mode)
    if ($PolicyPath) { $args += @("-Policy", $PolicyPath) }
    return Invoke-JsonNative -Command "powershell" -Arguments $args -FailureMessage "Transfer $Mode failed"
}

function Assert-ExactV32Runtime {
    param(
        [Parameter(Mandatory = $true)]$RuntimeEnvelope,
        [Parameter(Mandatory = $true)]$Policy
    )
    $runtime = $RuntimeEnvelope.runtime
    $expected = $Policy.runtime_contract.expected_binding
    foreach ($key in @("mode", "candidate_id", "profile_sha256")) {
        if ([string]$runtime.passage.$key -ne [string]$expected.$key) {
            throw "V32 runtime binding drifted at $key."
        }
    }
    $expectedPersonVit = [string]$Policy.runtime_contract.personvit_expected_sha256
    $personVitContract = $runtime.personvit_model_contract
    if ([string]$personVitContract.expected_sha256 -ne $expectedPersonVit) {
        throw "PersonViT enforced model contract drifted."
    }
    if (-not [bool]$personVitContract.enforced_on_engine_initialization) {
        throw "PersonViT model SHA contract is not enforced on engine initialization."
    }
    $reportedPersonVit = [string]$runtime.passage.personvit_model_sha256
    if ($reportedPersonVit -and $reportedPersonVit -ne $expectedPersonVit) {
        throw "Live passage status reports a different PersonViT model SHA."
    }
    $contractLivePersonVit = [string]$personVitContract.live_status_sha256
    if ($contractLivePersonVit -and $contractLivePersonVit -ne $expectedPersonVit) {
        throw "Live PersonViT model-contract status reports a different SHA."
    }
    if (-not [bool]$runtime.production_binding.matches) {
        throw "V32 runtime no longer matches the deployed production binding."
    }
}

function Assert-FreshLivePreflight {
    param(
        [Parameter(Mandatory = $true)]$Status,
        [Parameter(Mandatory = $true)][switch]$AllowActiveAudit,
        [switch]$AllowPreservationBacklog
    )
    $errors = [System.Collections.Generic.List[string]]::new()
    if (-not [bool]$Status.gates.frozen_chain_healthy) { $errors.Add("frozen evidence chain is unhealthy") }
    if (-not [bool]$Status.gates.live_runtime_matches_production_binding) { $errors.Add("live runtime binding drifted") }
    if (-not [bool]$Status.gates.live_inference_schedule_matches_policy) { $errors.Add("live inference schedule drifted") }
    if (-not [bool]$Status.gates.live_candidate_transfer_authorized) { $errors.Add("live candidate is not transfer-authorized") }
    if (-not [bool]$Status.gates.input_qualified_collector_supported) { $errors.Add("input-qualified collector is not active") }
    if (-not [bool]$Status.gates.opportunity_ledger_valid) { $errors.Add("opportunity ledger is invalid") }
    if ([int]$Status.audit_opportunities.ledger_gap_count -ne 0) { $errors.Add("opportunity ledger has gaps") }
    if (-not [bool]$Status.live_policy.conformant) { $errors.Add("live recorder policy drifted") }
    if (-not $AllowPreservationBacklog -and [int]$Status.preservation.uncovered_completed_session_count -ne 0) { $errors.Add("completed audits are not fully preserved") }
    if (-not $AllowActiveAudit -and [bool]$Status.live_policy.validation_audit_active) { $errors.Add("a validation audit is active") }
    if ($errors.Count) {
        throw "Acquisition supersession live preflight failed: $($errors -join '; ')"
    }
}

function Save-OpportunitySnapshot {
    param([Parameter(Mandatory = $true)]$Snapshot)
    $path = Join-Path ([System.IO.Path]::GetTempPath()) "smartcampus-supersede-opportunities-$PID-$([guid]::NewGuid().ToString('N')).json"
    $Snapshot | ConvertTo-Json -Depth 12 | Set-Content -LiteralPath $path -Encoding UTF8
    return $path
}

foreach ($required in @(
    $python, $policyHelper, $statusScript, $transferScript, $preserveScript,
    $activateScript, $jetsonHelper, $collectorPath
)) {
    if (-not (Test-Path -LiteralPath $required -PathType Leaf)) {
        throw "Required supersession input is missing: $required"
    }
}

. $policyHelper
$activePolicy = Get-PilotActiveProspectivePolicy -RepoRoot $repoRoot
$policyPath = [string]$activePolicy.path
$policy = Get-Content -LiteralPath $policyPath -Raw -Encoding UTF8 | ConvertFrom-Json
$collectorSha = (Get-FileHash -LiteralPath $collectorPath -Algorithm SHA256).Hash.ToLowerInvariant()

if ([string]$policy.frozen_candidate -ne "V32") { throw "Active prospective policy is not frozen to V32." }
if ([string]$policy.policy_id -eq $successorPolicyId) {
    throw "Successor policy id must differ from the active policy id."
}
if ([bool]$policy.candidate_tuning_allowed -or [bool]$policy.candidate.candidate_tuned_after_transfer) {
    throw "Active V32 policy permits or records tuning after transfer."
}

$plan = Get-SupersessionPlan -PolicyPath $policyPath
$status = Get-OperatorStatus
$runtimeEnvelope = Get-TransferJson -Mode "runtime-status"
Assert-ExactV32Runtime -RuntimeEnvelope $runtimeEnvelope -Policy $policy

if ($PlanOnly) {
    [pscustomobject]@{
        schema_version = 1
        mode = "pilot-passage-supersede-acquisition-policy"
        plan_only = $true
        active_policy = $activePolicy
        successor = [pscustomobject]@{
            policy_id = $successorPolicyId
            duration_seconds = $DurationSeconds
            interval_seconds = $IntervalSeconds
            jitter_seconds = $JitterSeconds
            saved_video_size = @($OutputWidth, $OutputHeight)
            local_utc_offset_minutes = $LocalUtcOffsetMinutes
            iso_weekdays = @($IsoWeekday)
            local_time_windows = @($LocalTimeWindow)
            collector_sha256 = $collectorSha
        }
        supersession_plan = $plan
        live = [pscustomobject]@{
            policy_conformant = [bool]$status.live_policy.conformant
            validation_audit_active = [bool]$status.live_policy.validation_audit_active
            uncovered_completed_audits = [int]$status.preservation.uncovered_completed_session_count
            opportunity_ledger_valid = [bool]$status.gates.opportunity_ledger_valid
            truth_target_reached = [bool]$plan.truth.target_reached
        }
    } | ConvertTo-Json -Depth 12
    exit 0
}

if ([bool]$plan.truth.target_reached) {
    throw "Candidate-blind truth target has already been reached. Use pilot close-at-truth-target instead."
}

$paused = $false
$closure = $null
try {
    if (-not [bool]$plan.already_closed_for_supersession) {
        # Preserve every audit already complete without opening candidate output.
        [void](Invoke-JsonNative -Command "powershell" -Arguments @(
            "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $preserveScript
        ) -FailureMessage "Pre-supersession audit preservation failed")
        $status = Get-OperatorStatus
        # A near-continuous 300s/301s schedule can finish another audit while
        # preservation/status is running. That transient backlog is expected and
        # is closed immediately after the recorder is drained and paused below.
        Assert-FreshLivePreflight -Status $status -AllowActiveAudit -AllowPreservationBacklog

        # Never truncate an audit that began under the predecessor policy. The
        # Jetson-side drain waits locally for the sub-second idle gap, stops the
        # recorder before another audit can start, then freezes the audit
        # schedule at interval=0 without touching the passage engine.
        & powershell -NoProfile -ExecutionPolicy Bypass -File $jetsonHelper recorder-audit-policy drain-pause
        if ($LASTEXITCODE -ne 0) {
            throw "Recorder audit drain-pause failed."
        }
        $paused = $true

        [void](Invoke-JsonNative -Command "powershell" -Arguments @(
            "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $preserveScript
        ) -FailureMessage "Post-pause audit preservation failed")
        $preservationCheck = Invoke-JsonNative -Command "powershell" -Arguments @(
            "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $preserveScript, "-PlanOnly"
        ) -FailureMessage "Post-pause preservation verification failed"
        if ([int]$preservationCheck.summary.new_session_count -ne 0) {
            throw "Post-pause preservation still has uncovered completed audits."
        }

        $pausedPolicy = Get-TransferJson -Mode "policy-status" -PolicyPath $policyPath
        if (
            [double]$pausedPolicy.live.interval_seconds -ne 0.0 -or
            [bool]$pausedPolicy.live.validation_audit_active -or
            -not [bool]$pausedPolicy.live.schedule_persisted
        ) {
            throw "Recorder is not in the required durable paused-audit state."
        }
        Assert-ExactV32Runtime -RuntimeEnvelope (Get-TransferJson -Mode "runtime-status") -Policy $policy

        $oldOpportunitySnapshot = Get-TransferJson -Mode "opportunities"
        $oldOpportunityPath = Save-OpportunitySnapshot -Snapshot $oldOpportunitySnapshot
        try {
            $oldOpportunityStatus = Invoke-JsonNative -Command $python -Arguments @(
                "-m", $harnessModule,
                "audit-opportunity-status",
                "--snapshot", $oldOpportunityPath,
                "--policy", $policyPath
            ) -FailureMessage "Paused predecessor opportunity verification failed"
        }
        finally {
            Remove-Item -LiteralPath $oldOpportunityPath -Force -ErrorAction SilentlyContinue
        }
        if (-not [bool]$oldOpportunityStatus.valid -or [int]$oldOpportunityStatus.summary.ledger_gap_count -ne 0) {
            throw "Predecessor opportunity ledger is invalid at the paused supersession boundary."
        }

        $plan = Get-SupersessionPlan -PolicyPath $policyPath
        if (-not [bool]$plan.ready_to_pause_and_close) {
            throw "Frozen evidence is not ready for acquisition supersession: $(@($plan.errors) -join '; ')"
        }
        $lastSessionId = [string]$plan.last_included_session_id
        if ($lastSessionId -notmatch '^(\d{8})_(\d{6})_[A-Za-z0-9]+$') {
            throw "Cannot derive supersession closure name from session $lastSessionId"
        }
        $stamp = "$($Matches[1])_$($Matches[2])"
        $closureName = if ([bool]$plan.empty_cohort) {
            "prospective_collection_closure_${stamp}_empty_acquisition_superseded_v1.json"
        }
        else {
            "prospective_collection_closure_${stamp}_acquisition_superseded_v1.json"
        }
        $closurePath = Join-Path $frozenDir $closureName
        $closureArgs = @(
            "-m", $harnessModule,
            "freeze-prospective-collection-closure",
            "--policy", $policyPath,
            "--last-session-id", $lastSessionId,
            "--output", $closurePath,
            "--reason", "acquisition_policy_superseded_before_truth_target"
        )
        if ([bool]$plan.empty_cohort) {
            $closureArgs += "--empty-cohort"
        }
        else {
            $preservationPath = [string]$plan.final_preservation.path
            if ((Get-FileHash -LiteralPath $preservationPath -Algorithm SHA256).Hash.ToLowerInvariant() -ne [string]$plan.final_preservation.sha256) {
                throw "Final predecessor preservation artifact changed before closure freeze."
            }
            $closureArgs += @("--preservation", $preservationPath)
        }
        $closure = Invoke-JsonNative -Command $python -Arguments $closureArgs -FailureMessage "Predecessor acquisition-policy closure freeze failed"
    }
    else {
        # Recovery path after a fail-closed partial transaction.
        $pausedPolicy = Get-TransferJson -Mode "policy-status" -PolicyPath $policyPath
        if ([double]$pausedPolicy.live.interval_seconds -ne 0.0 -or [bool]$pausedPolicy.live.validation_audit_active) {
            throw "Existing supersession closure requires audits to remain paused for recovery."
        }
        $paused = $true
        $closure = $plan.existing_closure
        $closurePath = [string]$closure.path
    }

    if (-not $closurePath) { $closurePath = [string]$closure.artifact }
    if (-not (Test-Path -LiteralPath $closurePath -PathType Leaf)) {
        throw "Frozen predecessor closure is missing: $closurePath"
    }

    # Deploy only the policy-bound collector file. recorder-deploy itself proves
    # the passage engine PID/restart count and persisted schedule did not change.
    $liveBeforeDeploy = Get-TransferJson -Mode "opportunities"
    $liveCollectorSha = [string]$liveBeforeDeploy.collector.implementation_sha256
    if ($liveCollectorSha -ne $collectorSha) {
        & powershell -NoProfile -ExecutionPolicy Bypass -File $jetsonHelper recorder-deploy $collectorRelativePath
        if ($LASTEXITCODE -ne 0) { throw "Selective automatic-recorder deploy failed." }
    }

    Assert-ExactV32Runtime -RuntimeEnvelope (Get-TransferJson -Mode "runtime-status") -Policy $policy
    $postDeploySnapshot = Get-TransferJson -Mode "opportunities"
    if ([string]$postDeploySnapshot.collector.implementation_sha256 -ne $collectorSha) {
        throw "Deployed collector SHA does not match the local successor collector."
    }
    if ([double]$postDeploySnapshot.collector.interval_seconds -ne 0.0 -or [bool]$postDeploySnapshot.collector.validation_audit_active) {
        throw "Recorder did not remain paused across collector deployment."
    }

    $opportunityPath = Save-OpportunitySnapshot -Snapshot $postDeploySnapshot
    try {
        if (-not (Test-Path -LiteralPath $successorPolicyPath -PathType Leaf)) {
            $freezeArgs = @(
                "-m", $harnessModule,
                "freeze-successor-prospective-policy",
                "--predecessor-policy", $policyPath,
                "--predecessor-closure", $closurePath,
                "--opportunity-snapshot", $opportunityPath,
                "--collector-implementation", $collectorPath,
                "--policy-id", $successorPolicyId,
                "--duration-seconds", [string]$DurationSeconds,
                "--interval-seconds", [string]$IntervalSeconds,
                "--jitter-seconds", [string]$JitterSeconds,
                "--output-width", [string]$OutputWidth,
                "--output-height", [string]$OutputHeight,
                "--local-utc-offset-minutes", [string]$LocalUtcOffsetMinutes
            )
            foreach ($weekday in @($IsoWeekday)) {
                $freezeArgs += @("--iso-weekday", [string]$weekday)
            }
            foreach ($window in @($LocalTimeWindow)) {
                $freezeArgs += @("--local-time-window", [string]$window)
            }
            $freezeArgs += @("--output", $successorPolicyPath)
            $successor = Invoke-JsonNative -Command $python -Arguments $freezeArgs -FailureMessage "Successor prospective policy freeze failed"
        }
        else {
            $successorPayload = Get-Content -LiteralPath $successorPolicyPath -Raw -Encoding UTF8 | ConvertFrom-Json
            $existingWeekdays = @($successorPayload.collection_schedule.iso_weekdays | ForEach-Object { [int]$_ }) -join ','
            $requestedWeekdays = @($IsoWeekday | ForEach-Object { [int]$_ }) -join ','
            $existingWindows = @($successorPayload.collection_schedule.local_time_windows | ForEach-Object { [string]$_ }) -join ','
            $requestedWindows = @($LocalTimeWindow | ForEach-Object { [string]$_ }) -join ','
            if (
                [string]$successorPayload.predecessor.policy_sha256 -ne [string]$activePolicy.sha256 -or
                [string]$successorPayload.predecessor.collection_closure_sha256 -ne (Get-FileHash -LiteralPath $closurePath -Algorithm SHA256).Hash.ToLowerInvariant() -or
                [string]$successorPayload.collector_contract.implementation_sha256 -ne $collectorSha -or
                [int]$successorPayload.collection_schedule.local_utc_offset_minutes -ne $LocalUtcOffsetMinutes -or
                $existingWeekdays -cne $requestedWeekdays -or
                $existingWindows -cne $requestedWindows
            ) {
                throw "Existing successor policy does not match this supersession transaction."
            }
            $successor = [pscustomobject]@{
                artifact = $successorPolicyPath
                sha256 = (Get-FileHash -LiteralPath $successorPolicyPath -Algorithm SHA256).Hash.ToLowerInvariant()
                policy_id = [string]$successorPayload.policy_id
            }
        }
    }
    finally {
        Remove-Item -LiteralPath $opportunityPath -Force -ErrorAction SilentlyContinue
    }

    $activation = Invoke-JsonNative -Command "powershell" -Arguments @(
        "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $activateScript,
        "-Policy", $successorPolicyPath
    ) -FailureMessage "Successor policy activation failed"

    $postStatus = Get-OperatorStatus
    if (-not [bool]$postStatus.live_policy.conformant) {
        throw "Successor policy activated but live recorder policy is not conformant."
    }
    if ([string]$postStatus.active_policy.sha256 -ne (Get-FileHash -LiteralPath $successorPolicyPath -Algorithm SHA256).Hash.ToLowerInvariant()) {
        throw "Active policy pointer does not match the frozen successor policy."
    }
    if (
        [int]$postStatus.live_policy.output_width -ne $OutputWidth -or
        [int]$postStatus.live_policy.output_height -ne $OutputHeight
    ) {
        throw "Successor live audit output geometry is not ${OutputWidth}x${OutputHeight}."
    }
    $liveWeekdays = @($postStatus.live_policy.iso_weekdays | ForEach-Object { [int]$_ }) -join ','
    $expectedWeekdays = @($IsoWeekday | ForEach-Object { [int]$_ }) -join ','
    $liveWindows = @($postStatus.live_policy.local_time_windows | ForEach-Object { [string]$_ }) -join ','
    $expectedWindows = @($LocalTimeWindow | ForEach-Object { [string]$_ }) -join ','
    if (
        [int]$postStatus.live_policy.local_utc_offset_minutes -ne $LocalUtcOffsetMinutes -or
        $liveWeekdays -cne $expectedWeekdays -or
        $liveWindows -cne $expectedWindows
    ) {
        throw "Successor live audit local-time scope does not match the frozen policy."
    }

    [pscustomobject]@{
        schema_version = 1
        mode = "pilot-passage-supersede-acquisition-policy"
        changed = $true
        predecessor_policy = [pscustomobject]@{
            path = $policyPath
            sha256 = [string]$activePolicy.sha256
        }
        closure = $closure
        collector = [pscustomobject]@{
            path = $collectorRelativePath
            sha256 = $collectorSha
            engine_isolation_verified_by_recorder_deploy = $true
        }
        successor_policy = $successor
        activation = $activation
        live = [pscustomobject]@{
            collection_state = [string]$postStatus.live_policy.collection_state
            conformant = [bool]$postStatus.live_policy.conformant
            duration_seconds = [double]$postStatus.live_policy.duration_seconds
            interval_seconds = [double]$postStatus.live_policy.interval_seconds
            jitter_seconds = [double]$postStatus.live_policy.jitter_seconds
            output_width = [int]$postStatus.live_policy.output_width
            output_height = [int]$postStatus.live_policy.output_height
            local_utc_offset_minutes = [int]$postStatus.live_policy.local_utc_offset_minutes
            iso_weekdays = @($postStatus.live_policy.iso_weekdays)
            local_time_windows = @($postStatus.live_policy.local_time_windows)
            validation_audit_active = [bool]$postStatus.live_policy.validation_audit_active
        }
    } | ConvertTo-Json -Depth 14
}
catch {
    if ($paused) {
        Write-Warning "Acquisition supersession failed after audits were paused. Collection remains fail-closed for recovery."
    }
    throw
}
