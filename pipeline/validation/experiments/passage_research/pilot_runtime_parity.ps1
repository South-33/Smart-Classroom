<#
.SYNOPSIS
Run laptop-versus-Jetson PassagePilotRuntime parity after prospective acceptance.

.DESCRIPTION
This is a post-accuracy qualification tool. It refuses before loading the
production Passage checkpoint unless the frozen prospective acceptance is
complete and passing, the cohort is closed/idle, and the live runtime still
matches the frozen candidate binding.

The probe uses deterministic synthetic tracker/lifecycle observations only. It
does not read prospective video or scored recording sidecars.
#>
param(
    [switch]$PlanOnly,

    [ValidateRange(0.0, 0.01)]
    [double]$ProbabilityTolerance = 0.00002
)

$ErrorActionPreference = "Stop"

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..\..\..")).Path
$python = Join-Path $repoRoot ".venv\Scripts\python.exe"
$qualificationStatusScript = Join-Path $PSScriptRoot "pilot_runtime_qualification_status.ps1"
$runtimeEvidenceHelper = Join-Path $PSScriptRoot "pilot_runtime_evidence.ps1"
$jetsonHelper = Join-Path $repoRoot "jetson\deploy\jetson.ps1"
$parityScriptRelative = "pipeline/validation/passage_runtime_parity.py"
$parityScript = Join-Path $repoRoot ($parityScriptRelative.Replace("/", "\"))
$configPath = Join-Path $repoRoot "config.json"
$frozenDir = Join-Path $PSScriptRoot "frozen"
$qualificationPlanPath = Join-Path $frozenDir "sep18_anonymous_pilot_runtime_qualification_v1.json"
$successReceiptPath = Join-Path $frozenDir "sep18_anonymous_pilot_runtime_parity_pass_v1.json"
$failureReceiptPath = Join-Path $frozenDir "sep18_anonymous_pilot_runtime_parity_fail_v1.json"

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

foreach ($required in @($python, $qualificationStatusScript, $runtimeEvidenceHelper, $jetsonHelper, $parityScript, $configPath, $qualificationPlanPath)) {
    if (-not (Test-Path -LiteralPath $required -PathType Leaf)) {
        throw "Required Passage runtime-parity input is missing: $required"
    }
}
. $runtimeEvidenceHelper

$qualificationPlan = Get-Content -LiteralPath $qualificationPlanPath -Raw -Encoding UTF8 | ConvertFrom-Json
$qualificationPlanSha = (Get-FileHash -LiteralPath $qualificationPlanPath -Algorithm SHA256).Hash.ToLowerInvariant()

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
if (-not $candidateId -or -not $modelRelative) {
    throw "Production Passage pilot is missing candidate_id or model_path."
}
$modelPath = Join-Path $repoRoot ($modelRelative.Replace("/", "\"))
if (-not (Test-Path -LiteralPath $modelPath -PathType Leaf)) {
    throw "Production Passage model does not exist: $modelPath"
}
$modelSha = (Get-FileHash -LiteralPath $modelPath -Algorithm SHA256).Hash.ToLowerInvariant()
$acceptanceCandidateSha = if ([string]$qualification.accuracy.accepted_model_sha256) {
    ([string]$qualification.accuracy.accepted_model_sha256).ToLowerInvariant()
}
else {
    ([string]$qualificationPlan.candidate.model_sha256).ToLowerInvariant()
}
$statusModelSha = ([string]$qualification.live_binding.model_sha256).ToLowerInvariant()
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
if ([math]::Abs([double]$qualificationPlan.parity_gate.probability_absolute_tolerance - $ProbabilityTolerance) -gt 1e-12) {
    $errors.Add("requested probability tolerance differs from the frozen runtime qualification plan")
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
if ($modelSha -ne $acceptanceCandidateSha) {
    $errors.Add("local Passage checkpoint SHA does not match accepted candidate")
}
if ($statusModelSha -ne $acceptanceCandidateSha) {
    $errors.Add("live Jetson Passage checkpoint SHA does not match accepted candidate")
}
if ([string]$qualification.next_action -ne "run_frozen_runtime_parity") {
    $errors.Add("production qualification next action is '$([string]$qualification.next_action)', not runtime parity")
}
if ($successReceiptExists) {
    $errors.Add("frozen runtime parity success receipt already exists; verify it with qualification-status instead of rerunning or rewriting the stage")
}
if ($failureReceiptExists) {
    $errors.Add("frozen runtime parity failure receipt already exists; the frozen failure rule permanently blocks rerunning this stage for the candidate")
}
$eligible = $errors.Count -eq 0

if ($PlanOnly) {
    [pscustomobject]@{
        schema_version = 1
        mode = "pilot-passage-runtime-parity"
        plan_only = $true
        production_candidate_loaded = $false
        eligible = $eligible
        candidate = [pscustomobject]@{
            candidate_id = $candidateId
            local_model_sha256 = $modelSha
            accepted_model_sha256 = $acceptanceCandidateSha
            live_model_sha256 = $statusModelSha
        }
        acceptance = [pscustomobject]@{
            full_acceptance_derived = [bool]$qualification.accuracy.full_acceptance_derived
            complete = [bool]$qualification.accuracy.complete
            pass = $qualification.accuracy.pass
            candidate_output_opened = [bool]$qualification.accuracy.candidate_output_opened
        }
        qualification_plan = [pscustomobject]@{
            path = $qualificationPlanPath
            sha256 = $qualificationPlanSha
            qualification_id = [string]$qualificationPlan.qualification_id
        }
        success_receipt_exists = $successReceiptExists
        failure_receipt_exists = $failureReceiptExists
        qualification_next_action = [string]$qualification.next_action
        collection_state = [string]$qualification.live_binding.collection_state
        audit_active = [bool]$qualification.live_binding.audit_active
        errors = @($errors)
        planned_steps = @(
            "run deterministic laptop PassagePilotRuntime probe",
            "selectively sync only pipeline/validation/passage_runtime_parity.py to Jetson",
            "run the same deterministic probe against the already-deployed Jetson checkpoint",
            "pull Jetson probe JSON and compare decision/event semantics within the frozen numeric tolerance"
        )
        probability_tolerance = $ProbabilityTolerance
    } | ConvertTo-Json -Depth 8
    exit 0
}

if (-not $eligible) {
    throw "Refusing production Passage runtime parity: $($errors -join '; ')"
}

$transactionId = "parity_$((Get-Date).ToUniversalTime().ToString('yyyyMMdd_HHmmss_fff'))_$($modelSha.Substring(0, 12))"
$outputRelative = "output/validation/passage_runtime_parity/$transactionId"
$outputRoot = Join-Path $repoRoot ($outputRelative.Replace("/", "\"))
$localProbe = Join-Path $outputRoot "laptop.json"
$jetsonProbeRelative = "$outputRelative/jetson.json"
$jetsonProbe = Join-Path $outputRoot "jetson.json"
$comparison = Join-Path $outputRoot "comparison.json"
New-Item -ItemType Directory -Force -Path $outputRoot | Out-Null

try {
    Invoke-NativeChecked $python @(
        $parityScript,
        "probe",
        "--model", $modelPath,
        "--candidate-id", $candidateId,
        "--output", $localProbe
    ) "Laptop Passage runtime parity probe failed"

    # This is a validation-only selective sync. It neither replaces the model
    # nor restarts any production service.
    Invoke-NativeChecked "powershell" @(
        "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $jetsonHelper,
        "sync",
        "-Only", $parityScriptRelative,
        "-IncludeUntracked"
    ) "Could not selectively sync Passage parity probe to Jetson"

    $remoteCommand = (
        "mkdir -p $outputRelative && " +
        ". .venv/bin/activate && " +
        "python $parityScriptRelative probe " +
        "--model $modelRelative " +
        "--candidate-id $candidateId " +
        "--output $jetsonProbeRelative"
    )
    Invoke-NativeChecked "powershell" @(
        "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $jetsonHelper,
        "exec", $remoteCommand
    ) "Jetson Passage runtime parity probe failed"

    Invoke-NativeChecked "powershell" @(
        "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $jetsonHelper,
        "pull", $jetsonProbeRelative, $jetsonProbeRelative
    ) "Could not pull Jetson Passage runtime parity probe"

    $comparisonArgs = @(
        $parityScript,
        "compare",
        "--reference", $localProbe,
        "--candidate", $jetsonProbe,
        "--probability-tolerance", ([string]$ProbabilityTolerance),
        "--output", $comparison
    )
    $comparisonLines = @(& $python @comparisonArgs)
    $comparisonExitCode = $LASTEXITCODE
    if ($comparisonExitCode -notin @(0, 2)) {
        throw "Passage runtime parity comparison failed before producing a gate result (exit $comparisonExitCode)"
    }
    $comparisonText = ($comparisonLines | ForEach-Object { [string]$_ }) -join "`n"
    if (-not $comparisonText.Trim()) {
        throw "Passage runtime parity comparison returned no JSON output."
    }
    try {
        $parity = $comparisonText | ConvertFrom-Json
    }
    catch {
        throw "Passage runtime parity comparison returned invalid JSON: $($_.Exception.Message)"
    }

    if (-not [bool]$parity.passed -or [int]$parity.mismatch_count -ne 0) {
        $failureReceipt = [pscustomobject]@{
            schema_version = 1
            mode = "passage-runtime-parity-fail"
            qualification_id = [string]$qualificationPlan.qualification_id
            qualification_plan_sha256 = $qualificationPlanSha
            recorded_at_utc = (Get-Date).ToUniversalTime().ToString("o")
            candidate_id = $candidateId
            model_sha256 = $modelSha
            probability_tolerance = $ProbabilityTolerance
            laptop_probe = [pscustomobject]@{
                path = "$outputRelative/laptop.json"
                sha256 = (Get-FileHash -LiteralPath $localProbe -Algorithm SHA256).Hash.ToLowerInvariant()
            }
            jetson_probe = [pscustomobject]@{
                path = "$outputRelative/jetson.json"
                sha256 = (Get-FileHash -LiteralPath $jetsonProbe -Algorithm SHA256).Hash.ToLowerInvariant()
            }
            comparison = [pscustomobject]@{
                path = "$outputRelative/comparison.json"
                sha256 = (Get-FileHash -LiteralPath $comparison -Algorithm SHA256).Hash.ToLowerInvariant()
                mismatch_count = [int]$parity.mismatch_count
            }
            passed = $false
        }
        Write-PilotRuntimeImmutableJson -Path $failureReceiptPath -Payload $failureReceipt
        throw "Passage runtime parity comparison did not pass; immutable failure receipt recorded at $failureReceiptPath"
    }
    $receipt = [pscustomobject]@{
        schema_version = 1
        mode = "passage-runtime-parity-pass"
        qualification_id = [string]$qualificationPlan.qualification_id
        qualification_plan_sha256 = $qualificationPlanSha
        recorded_at_utc = (Get-Date).ToUniversalTime().ToString("o")
        candidate_id = $candidateId
        model_sha256 = $modelSha
        probability_tolerance = $ProbabilityTolerance
        laptop_probe = [pscustomobject]@{
            path = "$outputRelative/laptop.json"
            sha256 = (Get-FileHash -LiteralPath $localProbe -Algorithm SHA256).Hash.ToLowerInvariant()
        }
        jetson_probe = [pscustomobject]@{
            path = "$outputRelative/jetson.json"
            sha256 = (Get-FileHash -LiteralPath $jetsonProbe -Algorithm SHA256).Hash.ToLowerInvariant()
        }
        comparison = [pscustomobject]@{
            path = "$outputRelative/comparison.json"
            sha256 = (Get-FileHash -LiteralPath $comparison -Algorithm SHA256).Hash.ToLowerInvariant()
            mismatch_count = [int]$parity.mismatch_count
        }
        passed = $true
    }
    Write-PilotRuntimeImmutableJson -Path $successReceiptPath -Payload $receipt

    [pscustomobject]@{
        schema_version = 1
        mode = "pilot-passage-runtime-parity"
        plan_only = $false
        production_candidate_loaded = $true
        candidate_id = $candidateId
        model_sha256 = $modelSha
        probability_tolerance = $ProbabilityTolerance
        laptop_probe = [pscustomobject]@{
            path = $localProbe
            sha256 = (Get-FileHash -LiteralPath $localProbe -Algorithm SHA256).Hash.ToLowerInvariant()
        }
        jetson_probe = [pscustomobject]@{
            path = $jetsonProbe
            sha256 = (Get-FileHash -LiteralPath $jetsonProbe -Algorithm SHA256).Hash.ToLowerInvariant()
        }
        comparison = [pscustomobject]@{
            path = $comparison
            sha256 = (Get-FileHash -LiteralPath $comparison -Algorithm SHA256).Hash.ToLowerInvariant()
            passed = [bool]$parity.passed
            mismatch_count = [int]$parity.mismatch_count
        }
        frozen_success_receipt = [pscustomobject]@{
            path = $successReceiptPath
            sha256 = (Get-FileHash -LiteralPath $successReceiptPath -Algorithm SHA256).Hash.ToLowerInvariant()
        }
        passed = [bool]$parity.passed
    } | ConvertTo-Json -Depth 8
}
catch {
    throw
}
