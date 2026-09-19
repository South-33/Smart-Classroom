<#
.SYNOPSIS
Run the frozen post-accuracy Passage Jetson soak stage.

.DESCRIPTION
This wrapper is deliberately unavailable for qualification until prospective
acceptance is complete and passing. It binds the live candidate and all runtime
qualification implementation files to the predeclared frozen plan before
starting either the short recording-contention gate or the sustained soak.
#>
param(
    [ValidateSet("short", "sustained")]
    [string]$Stage = "short",

    [switch]$PlanOnly
)

$ErrorActionPreference = "Stop"

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..\..\..")).Path
$qualificationStatusScript = Join-Path $PSScriptRoot "pilot_runtime_qualification_status.ps1"
$runtimeEvidenceHelper = Join-Path $PSScriptRoot "pilot_runtime_evidence.ps1"
$jetsonHelper = Join-Path $repoRoot "jetson\deploy\jetson.ps1"
$configPath = Join-Path $repoRoot "config.json"
$frozenDir = Join-Path $PSScriptRoot "frozen"
$qualificationPlanPath = Join-Path $frozenDir "sep18_anonymous_pilot_runtime_qualification_v1.json"
$successReceiptName = if ($Stage -eq "short") {
    "sep18_anonymous_pilot_runtime_short_soak_pass_v1.json"
}
else {
    "sep18_anonymous_pilot_runtime_sustained_soak_pass_v1.json"
}
$successReceiptPath = Join-Path $frozenDir $successReceiptName
$failureReceiptName = if ($Stage -eq "short") {
    "sep18_anonymous_pilot_runtime_short_soak_fail_v1.json"
}
else {
    "sep18_anonymous_pilot_runtime_sustained_soak_fail_v1.json"
}
$failureReceiptPath = Join-Path $frozenDir $failureReceiptName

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

function Invoke-NativeChecked {
    param(
        [Parameter(Mandatory = $true)][string]$Command,
        [Parameter(Mandatory = $true)][object[]]$Arguments,
        [Parameter(Mandatory = $true)][string]$FailureMessage
    )
    & $Command @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$FailureMessage (exit $LASTEXITCODE)"
    }
}

foreach ($required in @($qualificationStatusScript, $runtimeEvidenceHelper, $jetsonHelper, $configPath, $qualificationPlanPath)) {
    if (-not (Test-Path -LiteralPath $required -PathType Leaf)) {
        throw "Required Passage runtime-soak input is missing: $required"
    }
}
. $runtimeEvidenceHelper

$qualificationPlan = Get-Content -LiteralPath $qualificationPlanPath -Raw -Encoding UTF8 | ConvertFrom-Json
$qualificationPlanSha = (Get-FileHash -LiteralPath $qualificationPlanPath -Algorithm SHA256).Hash.ToLowerInvariant()
$stagePlan = if ($Stage -eq "short") {
    $qualificationPlan.short_contention_gate
}
else {
    $qualificationPlan.sustained_gate
}

$qualification = Invoke-JsonNative -Command "powershell" -Arguments @(
    "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $qualificationStatusScript
) -FailureMessage "Passage production qualification preflight failed"

$config = Get-Content -LiteralPath $configPath -Raw -Encoding UTF8 | ConvertFrom-Json
$passage = $config.passage
if (-not [bool]$passage.enabled -or [string]$passage.mode -ne "pilot") {
    throw "Production config does not contain an enabled Passage pilot."
}
$candidateId = [string]$passage.candidate_id
$modelRelative = [string]$passage.model_path
$modelPath = Join-Path $repoRoot ($modelRelative.Replace("/", "\"))
if (-not (Test-Path -LiteralPath $modelPath -PathType Leaf)) {
    throw "Production Passage model does not exist: $modelPath"
}
$modelSha = (Get-FileHash -LiteralPath $modelPath -Algorithm SHA256).Hash.ToLowerInvariant()
$acceptedSha = if ([string]$qualification.accuracy.accepted_model_sha256) {
    ([string]$qualification.accuracy.accepted_model_sha256).ToLowerInvariant()
}
else {
    ([string]$qualificationPlan.candidate.model_sha256).ToLowerInvariant()
}
$liveSha = ([string]$qualification.live_binding.model_sha256).ToLowerInvariant()
$successReceiptExists = Test-Path -LiteralPath $successReceiptPath -PathType Leaf
$failureReceiptExists = Test-Path -LiteralPath $failureReceiptPath -PathType Leaf

$errors = [System.Collections.Generic.List[string]]::new()
if ([string]$qualificationPlan.status -ne "frozen_before_runtime_measurement") {
    $errors.Add("runtime qualification plan is not frozen_before_runtime_measurement")
}
if ([string]$qualificationPlan.candidate.candidate_id -ne $candidateId) {
    $errors.Add("runtime qualification plan candidate_id does not match production config")
}
if ([string]$qualificationPlan.candidate.model_sha256 -ne $modelSha) {
    $errors.Add("runtime qualification plan model SHA does not match local checkpoint")
}
if ([string]$qualification.qualification_plan.sha256 -ne $qualificationPlanSha) {
    $errors.Add("qualification-status is reporting a different frozen runtime qualification plan")
}
if (-not [bool]$qualification.qualification_plan.bindings_healthy) {
    foreach ($errorText in @($qualification.qualification_plan.binding_errors)) {
        $errors.Add([string]$errorText)
    }
}
if (-not [bool]$qualification.accuracy.complete) {
    $errors.Add("prospective acceptance is incomplete")
}
if ($qualification.accuracy.pass -ne $true) {
    $errors.Add("prospective acceptance has not passed")
}
if (-not [bool]$qualification.accuracy.candidate_output_opened) {
    $errors.Add("prospective candidate output has not been lawfully opened/scored")
}
if ([bool]$qualification.live_binding.audit_active) {
    $errors.Add("validation audit is active")
}
if ([string]$qualification.live_binding.collection_state -notin @("paused_closed_cohort", "paused_truth_target")) {
    $errors.Add("prospective collection is not in a paused post-truth state")
}
if (-not [bool]$qualification.live_binding.state_healthy) {
    $errors.Add("pilot status is unhealthy")
}
if (-not [bool]$qualification.live_binding.healthy) {
    $errors.Add("live Passage runtime no longer matches the frozen policy")
}
if ([string]$qualification.accuracy.accepted_candidate_id -and $candidateId -ne [string]$qualification.accuracy.accepted_candidate_id) {
    $errors.Add("config candidate_id does not match accepted candidate")
}
if ($modelSha -ne $acceptedSha) {
    $errors.Add("local Passage checkpoint SHA does not match accepted candidate")
}
if ($liveSha -ne $acceptedSha) {
    $errors.Add("live Jetson Passage checkpoint SHA does not match accepted candidate")
}
if ([string]$stagePlan.expect_passage -ne "enabled") {
    $errors.Add("frozen runtime soak stage does not require Passage enabled")
}
if (-not [bool]$stagePlan.require_all_runner_gates) {
    $errors.Add("frozen runtime soak stage does not require every runner gate")
}
$expectedNextAction = if ($Stage -eq "short") { "run_frozen_short_contention_soak" } else { "run_frozen_sustained_soak" }
if ([string]$qualification.next_action -ne $expectedNextAction) {
    $errors.Add("production qualification next action is '$([string]$qualification.next_action)', not the $Stage soak")
}
if ($successReceiptExists) {
    $errors.Add("frozen runtime soak success receipt already exists; verify it with qualification-status instead of rerunning or rewriting the stage")
}
if ($failureReceiptExists) {
    $errors.Add("frozen runtime soak failure receipt already exists; the frozen failure rule permanently blocks rerunning this stage for the candidate")
}
$eligible = $errors.Count -eq 0

$durationArgs = if ($Stage -eq "short") {
    @("--duration", ([string][double]$stagePlan.duration_seconds))
}
else {
    @("--duration-hours", ([string][double]$stagePlan.duration_hours))
}
$recordingStressFps = [double]$stagePlan.recording_stress_fps
$stageDurationSeconds = if ($Stage -eq "short") {
    [double]$stagePlan.duration_seconds
}
else {
    [double]$stagePlan.duration_hours * 3600.0
}
$stageContract = [pscustomobject]@{
    duration_seconds = $stageDurationSeconds
    interval_seconds = [double]$stagePlan.interval_seconds
    startup_grace_seconds = [double]$stagePlan.startup_grace_seconds
    recording_stress_fps = $recordingStressFps
    expect_passage = [string]$stagePlan.expect_passage
    require_all_runner_gates = [bool]$stagePlan.require_all_runner_gates
}

if ($PlanOnly) {
    [pscustomobject]@{
        schema_version = 1
        mode = "pilot-passage-runtime-soak"
        plan_only = $true
        stage = $Stage
        production_candidate_benchmarked = $false
        eligible = $eligible
        candidate = [pscustomobject]@{
            candidate_id = $candidateId
            local_model_sha256 = $modelSha
            accepted_model_sha256 = $acceptedSha
            live_model_sha256 = $liveSha
        }
        qualification_plan = [pscustomobject]@{
            path = $qualificationPlanPath
            sha256 = $qualificationPlanSha
            qualification_id = [string]$qualificationPlan.qualification_id
        }
        success_receipt_exists = $successReceiptExists
        failure_receipt_exists = $failureReceiptExists
        frozen_stage = $stagePlan
        normalized_stage_contract = $stageContract
        acceptance = [pscustomobject]@{
            full_acceptance_derived = [bool]$qualification.accuracy.full_acceptance_derived
            complete = [bool]$qualification.accuracy.complete
            pass = $qualification.accuracy.pass
            candidate_output_opened = [bool]$qualification.accuracy.candidate_output_opened
        }
        prerequisites = [pscustomobject]@{
            parity_verified = [bool]$qualification.runtime.parity.valid
            short_contention_verified = [bool]$qualification.runtime.short_contention_soak.valid
        }
        qualification_next_action = [string]$qualification.next_action
        collection_state = [string]$qualification.live_binding.collection_state
        audit_active = [bool]$qualification.live_binding.audit_active
        errors = @($errors)
        next_action = if ($eligible) { "run_frozen_jetson_soak_stage" } else { "keep_runtime_benchmark_closed" }
    } | ConvertTo-Json -Depth 10
    exit 0
}

if (-not $eligible) {
    throw "Refusing production Passage runtime soak: $($errors -join '; ')"
}

$transactionId = "runtime_$($Stage)_$((Get-Date).ToUniversalTime().ToString('yyyyMMdd_HHmmss_fff'))_$($modelSha.Substring(0, 12))"
$outputRelative = "output/validation/passage_runtime_qualification/$transactionId.json"
$localOutput = Join-Path $repoRoot ($outputRelative.Replace("/", "\"))
$localParent = Split-Path -Parent $localOutput
if ($localParent) {
    New-Item -ItemType Directory -Force -Path $localParent | Out-Null
}

# Validation-only selective sync. No runtime service is restarted.
Invoke-NativeChecked "powershell" @(
    "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $jetsonHelper,
    "sync",
    "-Only", "jetson/services/soak.py"
) "Could not selectively sync frozen Passage soak runner to Jetson"

$soakArgs = @(
    "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $jetsonHelper,
    "soak"
) + $durationArgs + @(
    "--interval-seconds", ([string][double]$stagePlan.interval_seconds),
    "--startup-grace-seconds", ([string][double]$stagePlan.startup_grace_seconds),
    "--recording-stress-fps", ([string]$recordingStressFps),
    "--expect-passage", "enabled",
    "--output", $outputRelative
)

& powershell @soakArgs
$soakExitCode = $LASTEXITCODE

$pullError = $null
try {
    Invoke-NativeChecked "powershell" @(
        "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $jetsonHelper,
        "pull", $outputRelative, $outputRelative
    ) "Could not pull Passage runtime soak evidence"
}
catch {
    $pullError = $_.Exception.Message
}

if ($null -ne $pullError) {
    throw "Passage runtime soak exited $soakExitCode and evidence pull failed: $pullError"
}
if (-not (Test-Path -LiteralPath $localOutput -PathType Leaf)) {
    throw "Passage runtime soak evidence was not pulled: $localOutput"
}
$soak = Get-Content -LiteralPath $localOutput -Raw -Encoding UTF8 | ConvertFrom-Json
$evidenceSha = (Get-FileHash -LiteralPath $localOutput -Algorithm SHA256).Hash.ToLowerInvariant()
$passed = [bool]($soakExitCode -eq 0 -and [bool]$soak.passed)

if ($passed) {
    $receipt = [pscustomobject]@{
        schema_version = 1
        mode = "passage-runtime-soak-pass"
        qualification_id = [string]$qualificationPlan.qualification_id
        qualification_plan_sha256 = $qualificationPlanSha
        recorded_at_utc = (Get-Date).ToUniversalTime().ToString("o")
        stage = $Stage
        candidate_id = $candidateId
        model_sha256 = $modelSha
        stage_contract = $stageContract
        evidence = [pscustomobject]@{
            path = $outputRelative
            sha256 = $evidenceSha
            duration_seconds = [double]$soak.duration_seconds
            passed = [bool]$soak.passed
            passage_timing = $soak.timing_windows_after_grace.passage_ms
        }
        passed = $true
    }
    Write-PilotRuntimeImmutableJson -Path $successReceiptPath -Payload $receipt
}
else {
    $failedGates = @(
        $soak.gates.psobject.Properties |
            Where-Object { $_.Value -ne $true } |
            ForEach-Object { [string]$_.Name }
    )
    if ($failedGates.Count -eq 0) {
        throw "Passage runtime soak returned a failing result without a failed runner gate; treating this as indeterminate infrastructure evidence rather than a qualification failure"
    }
    $failureReceipt = [pscustomobject]@{
        schema_version = 1
        mode = "passage-runtime-soak-fail"
        qualification_id = [string]$qualificationPlan.qualification_id
        qualification_plan_sha256 = $qualificationPlanSha
        recorded_at_utc = (Get-Date).ToUniversalTime().ToString("o")
        stage = $Stage
        candidate_id = $candidateId
        model_sha256 = $modelSha
        stage_contract = $stageContract
        soak_exit_code = $soakExitCode
        failed_gates = @($failedGates)
        evidence = [pscustomobject]@{
            path = $outputRelative
            sha256 = $evidenceSha
            duration_seconds = [double]$soak.duration_seconds
            passed = [bool]$soak.passed
            passage_timing = $soak.timing_windows_after_grace.passage_ms
        }
        passed = $false
    }
    Write-PilotRuntimeImmutableJson -Path $failureReceiptPath -Payload $failureReceipt
}

[pscustomobject]@{
    schema_version = 1
    mode = "pilot-passage-runtime-soak"
    plan_only = $false
    stage = $Stage
    candidate_id = $candidateId
    model_sha256 = $modelSha
    soak_exit_code = $soakExitCode
    evidence = [pscustomobject]@{
        path = $localOutput
        sha256 = $evidenceSha
        passed = [bool]$soak.passed
        passage_timing = $soak.timing_windows_after_grace.passage_ms
    }
    frozen_success_receipt = if ($passed) {
        [pscustomobject]@{
            path = $successReceiptPath
            sha256 = (Get-FileHash -LiteralPath $successReceiptPath -Algorithm SHA256).Hash.ToLowerInvariant()
        }
    } else { $null }
    frozen_failure_receipt = if (-not $passed) {
        [pscustomobject]@{
            path = $failureReceiptPath
            sha256 = (Get-FileHash -LiteralPath $failureReceiptPath -Algorithm SHA256).Hash.ToLowerInvariant()
        }
    } else { $null }
    passed = $passed
} | ConvertTo-Json -Depth 10

if (-not $passed) {
    exit 2
}
