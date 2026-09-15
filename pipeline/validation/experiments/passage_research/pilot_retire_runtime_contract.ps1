<#
.SYNOPSIS
Fail-closed retirement of a prospective passage cohort after its live runtime contract was intentionally superseded.

.DESCRIPTION
This transaction never opens candidate output and never claims the old policy
qualified. It preserves every completed audit, drains and pauses the independent
validation-audit schedule, freezes the physical upper boundary at the latest
completed audit, and marks that closure ineligible for scoring under the old
runtime contract.

Use this only when root production policy intentionally has passage disabled.
Future successor evaluation must freeze its own evidence contract before opening
candidate output. The passage engine is never restarted by this script.
#>
param(
    [switch]$PlanOnly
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
$configPath = Join-Path $repoRoot "config.json"
$harnessModule = "pipeline.validation.experiments.passage_research.pilot_auto_passage_harness"
$ineligibilityReason = "production passage runtime was intentionally disabled before the old prospective policy reached a valid qualification closure; frozen camera-only evidence may be reused only under a separately frozen successor evaluation contract"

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

function Get-TransferJson {
    param(
        [Parameter(Mandatory = $true)][string]$Mode,
        [string]$PolicyPath
    )
    $args = @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $transferScript, $Mode)
    if ($PolicyPath) { $args += @("-Policy", $PolicyPath) }
    return Invoke-JsonNative -Command "powershell" -Arguments $args -FailureMessage "Transfer $Mode failed"
}

function Get-RetirementPlan {
    param([Parameter(Mandatory = $true)][string]$PolicyPath)
    $inbox = Get-TransferJson -Mode "inbox"
    $tempInbox = Join-Path ([System.IO.Path]::GetTempPath()) "smartcampus-retire-inbox-$PID-$([guid]::NewGuid().ToString('N')).json"
    try {
        $inbox | ConvertTo-Json -Depth 10 | Set-Content -LiteralPath $tempInbox -Encoding UTF8
        return Invoke-JsonNative -Command $python -Arguments @(
            "-m", $harnessModule,
            "prospective-runtime-retirement-plan",
            "--frozen-dir", $frozenDir,
            "--policy", $PolicyPath,
            "--inbox", $tempInbox
        ) -FailureMessage "Prospective runtime retirement preflight failed"
    }
    finally {
        Remove-Item -LiteralPath $tempInbox -Force -ErrorAction SilentlyContinue
    }
}

function Assert-RetirementIntent {
    param([Parameter(Mandatory = $true)]$Status)
    $errors = [System.Collections.Generic.List[string]]::new()
    if ([bool]$Status.gates.production_passage_enabled) {
        $errors.Add("root production policy still enables passage")
    }
    if (-not [bool]$Status.gates.frozen_chain_healthy) {
        $errors.Add("frozen evidence chain is unhealthy")
    }
    if ([int]$Status.preservation.uncovered_completed_session_count -ne 0) {
        $errors.Add("completed audits are not fully preserved")
    }
    if ([int]$Status.prospective_evidence.candidate_score_artifact_count -ne 0) {
        $errors.Add("candidate output has already been opened")
    }
    $runtimeStillMatchesOldPolicy = (
        [bool]$Status.gates.live_runtime_matches_production_binding -and
        [bool]$Status.gates.live_inference_schedule_matches_policy -and
        [bool]$Status.gates.live_candidate_transfer_authorized
    )
    if ($runtimeStillMatchesOldPolicy) {
        $errors.Add("old prospective runtime contract is still live; use the normal truth-target close path")
    }
    if ($errors.Count) {
        throw "Runtime retirement intent check failed: $($errors -join '; ')"
    }
}

foreach ($required in @(
    $python, $policyHelper, $statusScript, $transferScript, $preserveScript,
    $jetsonHelper, $configPath
)) {
    if (-not (Test-Path -LiteralPath $required -PathType Leaf)) {
        throw "Required retirement input is missing: $required"
    }
}

. $policyHelper
$activePolicy = Get-PilotActiveProspectivePolicy -RepoRoot $repoRoot
$policyPath = [string]$activePolicy.path
$config = Get-Content -LiteralPath $configPath -Raw -Encoding UTF8 | ConvertFrom-Json
if ([bool]$config.passage.enabled) {
    throw "Refusing runtime retirement while root production config still enables passage."
}

$status = Get-OperatorStatus
Assert-RetirementIntent -Status $status
$plan = Get-RetirementPlan -PolicyPath $policyPath

if ($PlanOnly) {
    [pscustomobject]@{
        schema_version = 1
        mode = "pilot-passage-retire-runtime-contract"
        plan_only = $true
        eligible = [bool]$plan.ready_to_pause_and_retire
        already_retired = [bool]$plan.already_retired
        retirement_plan = $plan
        live = [pscustomobject]@{
            collection_state = [string]$status.live_policy.collection_state
            validation_audit_active = [bool]$status.live_policy.validation_audit_active
            all_closed_audits_preserved = [bool]$status.gates.all_currently_closed_remote_audits_frozen
            production_passage_enabled = [bool]$status.gates.production_passage_enabled
            runtime_binding_matches = [bool]$status.gates.live_runtime_matches_production_binding
            inference_schedule_matches = [bool]$status.gates.live_inference_schedule_matches_policy
            candidate_transfer_authorized = [bool]$status.gates.live_candidate_transfer_authorized
            opportunity_ledger_valid = [bool]$status.gates.opportunity_ledger_valid
            candidate_output_opened = ([int]$status.prospective_evidence.candidate_score_artifact_count -ne 0)
        }
        qualification = [pscustomobject]@{
            eligible_for_original_policy_scoring = $false
            ineligibility_reason = $ineligibilityReason
        }
    } | ConvertTo-Json -Depth 12
    exit 0
}

if ([bool]$plan.already_retired) {
    if (-not [bool]$status.gates.retired_cohort_pause_healthy) {
        throw "A retirement closure exists but the recorder is not in a healthy retired-cohort pause."
    }
    [pscustomobject]@{
        schema_version = 1
        mode = "pilot-passage-retire-runtime-contract"
        changed = $false
        already_retired = $true
        retirement_plan = $plan
        post_status = [pscustomobject]@{
            collection_state = [string]$status.live_policy.collection_state
            retired_cohort_pause_healthy = [bool]$status.gates.retired_cohort_pause_healthy
        }
    } | ConvertTo-Json -Depth 10
    exit 0
}
if (-not [bool]$plan.ready_to_pause_and_retire) {
    throw "Frozen evidence is not ready for runtime retirement: $(@($plan.errors) -join '; ')"
}

$paused = $false
try {
    # First make every already-completed audit durable locally. This operation is
    # candidate-blind and can safely happen while a final independent audit is active.
    [void](Invoke-JsonNative -Command "powershell" -Arguments @(
        "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $preserveScript
    ) -FailureMessage "Pre-retirement audit preservation failed")

    $status = Get-OperatorStatus
    Assert-RetirementIntent -Status $status

    # Drain any audit that began before retirement, then atomically leave the
    # persisted audit schedule paused. The Jetson helper verifies engine isolation.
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

    $plan = Get-RetirementPlan -PolicyPath $policyPath
    if (-not [bool]$plan.ready_to_pause_and_retire) {
        throw "Post-pause evidence is not ready for runtime retirement: $(@($plan.errors) -join '; ')"
    }
    $lastSessionId = [string]$plan.last_included_session_id
    if ($lastSessionId -notmatch '^(\d{8})_(\d{6})_[A-Za-z0-9]+$') {
        throw "Cannot derive retirement closure name from session $lastSessionId"
    }
    $stamp = "$($Matches[1])_$($Matches[2])"
    $closurePath = Join-Path $frozenDir "prospective_collection_closure_${stamp}_runtime_contract_retired_v1.json"
    $closureArgs = @(
        "-m", $harnessModule,
        "freeze-prospective-collection-closure",
        "--policy", $policyPath,
        "--last-session-id", $lastSessionId,
        "--output", $closurePath,
        "--reason", "runtime_contract_superseded_before_valid_truth_target_close",
        "--qualification-ineligible",
        "--qualification-ineligibility-reason", $ineligibilityReason
    )
    if ([bool]$plan.empty_cohort) {
        $closureArgs += "--empty-cohort"
    }
    else {
        $preservationPath = [string]$plan.final_preservation.path
        if (-not (Test-Path -LiteralPath $preservationPath -PathType Leaf)) {
            throw "Final retirement preservation artifact is missing: $preservationPath"
        }
        $actualPreservationSha = (Get-FileHash -LiteralPath $preservationPath -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($actualPreservationSha -ne [string]$plan.final_preservation.sha256) {
            throw "Final retirement preservation artifact changed before closure freeze."
        }
        $closureArgs += @("--preservation", $preservationPath)
    }
    $closure = Invoke-JsonNative -Command $python -Arguments $closureArgs -FailureMessage "Runtime-retirement closure freeze failed"

    $postStatus = Get-OperatorStatus
    if (-not [bool]$postStatus.gates.retired_cohort_pause_healthy) {
        throw "Retirement closure was written but postflight does not recognize a healthy retired-cohort pause."
    }
    if ([bool]$postStatus.collection_closure.qualification_eligible) {
        throw "Retirement closure unexpectedly remains eligible for original-policy scoring."
    }
    if ([int]$postStatus.prospective_evidence.candidate_score_artifact_count -ne 0) {
        throw "Candidate output was opened during retirement."
    }

    [pscustomobject]@{
        schema_version = 1
        mode = "pilot-passage-retire-runtime-contract"
        changed = $true
        paused = $true
        last_included_session_id = $lastSessionId
        closure = $closure
        qualification = [pscustomobject]@{
            eligible_for_original_policy_scoring = $false
            ineligibility_reason = $ineligibilityReason
        }
        post_status = [pscustomobject]@{
            collection_state = [string]$postStatus.live_policy.collection_state
            retired_cohort_pause_healthy = [bool]$postStatus.gates.retired_cohort_pause_healthy
            all_closed_audits_preserved = [bool]$postStatus.gates.all_currently_closed_remote_audits_frozen
            candidate_blind_truth_ready_for_original_policy_scoring = [bool]$postStatus.gates.candidate_blind_truth_ready_for_scoring
            candidate_score_artifact_count = [int]$postStatus.prospective_evidence.candidate_score_artifact_count
        }
        next_action = "freeze a successor evaluation contract before opening any successor candidate output"
    } | ConvertTo-Json -Depth 12
}
catch {
    if ($paused) {
        Write-Warning "Audits are paused. Retirement failed after pause, so collection remains fail-closed for investigation."
    }
    throw
}
