<#
.SYNOPSIS
Summarize the frozen Passage production-qualification state.

.DESCRIPTION
This command is read-only. It combines prospective acceptance with the exact
post-accuracy runtime qualification plan and verifies any frozen parity/soak
success receipts against their underlying evidence bytes.
#>
param(
    [switch]$Compact
)

$ErrorActionPreference = "Stop"

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..\..\..")).Path
$python = Join-Path $repoRoot ".venv\Scripts\python.exe"
$policyHelper = Join-Path $PSScriptRoot "pilot_policy.ps1"
$statusScript = Join-Path $PSScriptRoot "pilot_status.ps1"
$runtimeEvidenceHelper = Join-Path $PSScriptRoot "pilot_runtime_evidence.ps1"
$configPath = Join-Path $repoRoot "config.json"
$frozenDir = Join-Path $PSScriptRoot "frozen"
$qualificationPlanPath = Join-Path $frozenDir "sep18_anonymous_pilot_runtime_qualification_v1.json"
$parityReceiptPath = Join-Path $frozenDir "sep18_anonymous_pilot_runtime_parity_pass_v1.json"
$parityFailureReceiptPath = Join-Path $frozenDir "sep18_anonymous_pilot_runtime_parity_fail_v1.json"
$shortReceiptPath = Join-Path $frozenDir "sep18_anonymous_pilot_runtime_short_soak_pass_v1.json"
$shortFailureReceiptPath = Join-Path $frozenDir "sep18_anonymous_pilot_runtime_short_soak_fail_v1.json"
$sustainedReceiptPath = Join-Path $frozenDir "sep18_anonymous_pilot_runtime_sustained_soak_pass_v1.json"
$sustainedFailureReceiptPath = Join-Path $frozenDir "sep18_anonymous_pilot_runtime_sustained_soak_fail_v1.json"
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

foreach ($required in @($python, $policyHelper, $statusScript, $runtimeEvidenceHelper, $configPath, $qualificationPlanPath)) {
    if (-not (Test-Path -LiteralPath $required -PathType Leaf)) {
        throw "Required Passage runtime qualification input is missing: $required"
    }
}
. $runtimeEvidenceHelper

. $policyHelper
$activePolicy = Get-PilotActiveProspectivePolicy -RepoRoot $repoRoot
$policyPath = [string]$activePolicy.path
$qualificationPlan = Get-Content -LiteralPath $qualificationPlanPath -Raw -Encoding UTF8 | ConvertFrom-Json
$qualificationPlanSha = (Get-FileHash -LiteralPath $qualificationPlanPath -Algorithm SHA256).Hash.ToLowerInvariant()

$status = Invoke-JsonNative -Command "powershell" -Arguments @(
    "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $statusScript, "-Compact"
) -FailureMessage "Pilot Passage status failed"
$statusTruthCrossings = [int]$status.evidence.frozen_truth_crossings
$statusTruthTarget = [int]$status.evidence.truth_crossing_target
$statusCandidateOutputOpened = [bool]$status.evidence.candidate_output_consulted
$needsAcceptanceDerivation = (
    $statusTruthCrossings -ge $statusTruthTarget -or
    [string]$status.collection_state -ne "scheduled_open_cohort" -or
    $statusCandidateOutputOpened
)
$acceptance = if ($needsAcceptanceDerivation) {
    Invoke-JsonNative -Command $python -Arguments @(
        "-m", $harnessModule,
        "prospective-acceptance-status",
        "--frozen-dir", $frozenDir,
        "--policy", $policyPath,
        "--compact"
    ) -FailureMessage "Prospective acceptance status failed"
}
else {
    $null
}

$config = Get-Content -LiteralPath $configPath -Raw -Encoding UTF8 | ConvertFrom-Json
$candidateId = [string]$config.passage.candidate_id
$modelPath = Join-Path $repoRoot (([string]$config.passage.model_path).Replace("/", "\"))
$modelSha = if (Test-Path -LiteralPath $modelPath -PathType Leaf) {
    (Get-FileHash -LiteralPath $modelPath -Algorithm SHA256).Hash.ToLowerInvariant()
}
else {
    ""
}

$bindingErrors = [System.Collections.Generic.List[string]]::new()
$acceptedCandidateId = if ($null -eq $acceptance) { $null } else { [string]$acceptance.candidate.candidate_id }
$acceptedModelSha = if ($null -eq $acceptance) { $null } else { ([string]$acceptance.candidate.sha256).ToLowerInvariant() }
if ([string]$qualificationPlan.status -ne "frozen_before_runtime_measurement") {
    $bindingErrors.Add("runtime qualification plan is not frozen_before_runtime_measurement")
}
if ([string]$qualificationPlan.prerequisite.prospective_policy_sha256 -ne [string]$activePolicy.sha256) {
    $bindingErrors.Add("runtime qualification plan is bound to a different prospective policy")
}
if ([string]$qualificationPlan.candidate.candidate_id -ne $candidateId) {
    $bindingErrors.Add("runtime qualification candidate_id changed")
}
if (([string]$qualificationPlan.candidate.model_sha256).ToLowerInvariant() -ne $modelSha) {
    $bindingErrors.Add("runtime qualification model SHA changed")
}
if ($null -ne $acceptance -and [bool]$acceptance.acceptance_complete -and $acceptedCandidateId -ne $candidateId) {
    $bindingErrors.Add("accepted prospective candidate_id does not match the frozen runtime candidate")
}
if ($null -ne $acceptance -and [bool]$acceptance.acceptance_complete -and $acceptedModelSha -ne $modelSha) {
    $bindingErrors.Add("accepted prospective model SHA does not match the frozen runtime candidate")
}
foreach ($binding in @(
    $qualificationPlan.implementation_binding.pilot_runtime,
    $qualificationPlan.implementation_binding.engine,
    $qualificationPlan.implementation_binding.production_config,
    $qualificationPlan.implementation_binding.parity_probe,
    $qualificationPlan.implementation_binding.soak_runner
)) {
    $bindingPath = Resolve-PilotRuntimeEvidencePath -RepoRoot $repoRoot -RelativePath ([string]$binding.path)
    if (-not $bindingPath -or -not (Test-Path -LiteralPath $bindingPath -PathType Leaf)) {
        $bindingErrors.Add("runtime qualification binding is missing: $([string]$binding.path)")
        continue
    }
    $actual = (Get-FileHash -LiteralPath $bindingPath -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($actual -ne ([string]$binding.sha256).ToLowerInvariant()) {
        $bindingErrors.Add("runtime qualification binding changed: $([string]$binding.path)")
    }
}
$bindingsHealthy = $bindingErrors.Count -eq 0
$liveBindingErrors = [System.Collections.Generic.List[string]]::new()
if (-not [bool]$status.production.matches_policy) {
    $liveBindingErrors.Add("live production Passage binding does not match the frozen prospective policy")
}
if ([string]$status.production.candidate_id -ne $candidateId) {
    $liveBindingErrors.Add("live production Passage candidate_id does not match the frozen runtime candidate")
}
if (([string]$status.production.model_sha256).ToLowerInvariant() -ne $modelSha) {
    $liveBindingErrors.Add("live production Passage model SHA does not match the frozen runtime candidate")
}
$liveBindingHealthy = $liveBindingErrors.Count -eq 0

$receiptStatusCommon = @{
    RepoRoot = $repoRoot
    QualificationPlan = $qualificationPlan
    QualificationPlanSha = $qualificationPlanSha
    CandidateId = $candidateId
    ModelSha = $modelSha
}
$parity = Get-PilotRuntimeReceiptStatus @receiptStatusCommon -Path $parityReceiptPath -ExpectedMode "passage-runtime-parity-pass"
$parityFailure = Get-PilotRuntimeReceiptStatus @receiptStatusCommon -Path $parityFailureReceiptPath -ExpectedMode "passage-runtime-parity-fail" -ExpectedOutcome "fail"
$short = Get-PilotRuntimeReceiptStatus @receiptStatusCommon -Path $shortReceiptPath -ExpectedMode "passage-runtime-soak-pass" -ExpectedStage "short"
$shortFailure = Get-PilotRuntimeReceiptStatus @receiptStatusCommon -Path $shortFailureReceiptPath -ExpectedMode "passage-runtime-soak-fail" -ExpectedStage "short" -ExpectedOutcome "fail"
$sustained = Get-PilotRuntimeReceiptStatus @receiptStatusCommon -Path $sustainedReceiptPath -ExpectedMode "passage-runtime-soak-pass" -ExpectedStage "sustained"
$sustainedFailure = Get-PilotRuntimeReceiptStatus @receiptStatusCommon -Path $sustainedFailureReceiptPath -ExpectedMode "passage-runtime-soak-fail" -ExpectedStage "sustained" -ExpectedOutcome "fail"
$parityOutcome = Get-PilotRuntimeStageOutcome -Name "parity" -PassStatus $parity -FailureStatus $parityFailure
$shortOutcome = Get-PilotRuntimeStageOutcome -Name "short_contention_soak" -PassStatus $short -FailureStatus $shortFailure
$sustainedOutcome = Get-PilotRuntimeStageOutcome -Name "sustained_soak" -PassStatus $sustained -FailureStatus $sustainedFailure
$runtimeEvidenceIntegrityErrors = [System.Collections.Generic.List[string]]::new()
foreach ($outcome in @($parityOutcome, $shortOutcome, $sustainedOutcome)) {
    foreach ($errorText in @($outcome.evidence_integrity_errors)) {
        $runtimeEvidenceIntegrityErrors.Add([string]$errorText)
    }
}
$runtimeEvidenceIntegrityHealthy = $runtimeEvidenceIntegrityErrors.Count -eq 0
$runtimeTerminalFailures = @(
    if ([bool]$parityOutcome.terminal_failure) { "parity" }
    if ([bool]$shortOutcome.terminal_failure) { "short_contention_soak" }
    if ([bool]$sustainedOutcome.terminal_failure) { "sustained_soak" }
)
$runtimeFailedTerminal = $runtimeTerminalFailures.Count -gt 0

$accuracyComplete = $null -ne $acceptance -and [bool]$acceptance.acceptance_complete
$accuracyPassed = $accuracyComplete -and $acceptance.pass -eq $true
$accuracyFailed = $accuracyComplete -and $acceptance.pass -eq $false
$accuracyPassValue = if ($null -eq $acceptance) { $null } else { $acceptance.pass }
$truthCrossings = if ($null -eq $acceptance) { $statusTruthCrossings } else { [int]$acceptance.truth.crossings }
$truthTarget = if ($null -eq $acceptance) { $statusTruthTarget } else { [int]$acceptance.truth.minimum_crossings }
$truthCrossingsRemaining = if ($null -eq $acceptance) {
    [Math]::Max(0, $statusTruthTarget - $statusTruthCrossings)
}
else {
    [int]$acceptance.truth.remaining_crossings
}
$candidateOutputOpened = if ($null -eq $acceptance) {
    $statusCandidateOutputOpened
}
else {
    [bool]$acceptance.scoring.candidate_output_opened
}
$runtimePassed = (
    $bindingsHealthy -and
    $liveBindingHealthy -and
    $runtimeEvidenceIntegrityHealthy -and
    -not $runtimeFailedTerminal -and
    [bool]$parity.valid -and
    [bool]$short.valid -and
    [bool]$sustained.valid
)
$productionQualified = $accuracyPassed -and $runtimePassed

$nextAction = if ($accuracyFailed) {
    "prospective_accuracy_failed"
}
elseif (-not $accuracyPassed) {
    [string]$status.next_action
}
elseif (-not $liveBindingHealthy) {
    "restore_frozen_live_production_binding_before_runtime_qualification"
}
elseif (-not $bindingsHealthy) {
    "resolve_runtime_qualification_binding_drift_before_measurement"
}
elseif (-not $runtimeEvidenceIntegrityHealthy) {
    "runtime_qualification_evidence_integrity_failure"
}
elseif ($runtimeFailedTerminal) {
    "runtime_qualification_failed_terminal"
}
elseif (-not [bool]$parity.valid) {
    "run_frozen_runtime_parity"
}
elseif (-not [bool]$short.valid) {
    "run_frozen_short_contention_soak"
}
elseif (-not [bool]$sustained.valid) {
    "run_frozen_sustained_soak"
}
else {
    "production_qualified"
}
$nextCommand = if ($accuracyFailed) {
    $null
}
elseif (-not $accuracyPassed) {
    if ([string]::IsNullOrWhiteSpace([string]$status.next_command)) { $null } else { [string]$status.next_command }
}
else {
    switch ($nextAction) {
        "run_frozen_runtime_parity" { ".\dev.ps1 validate pilot-passage runtime-parity" }
        "run_frozen_short_contention_soak" { ".\dev.ps1 validate pilot-passage runtime-soak short" }
        "run_frozen_sustained_soak" { ".\dev.ps1 validate pilot-passage runtime-soak sustained" }
        default { $null }
    }
}
$nextStep = if (-not $accuracyPassed -and -not $accuracyFailed -and $null -ne $status.next_step) {
    $status.next_step
}
elseif (-not [string]::IsNullOrWhiteSpace([string]$nextCommand)) {
    [pscustomobject]@{
        kind = "run_command"
        owner = "active_coding_agent"
        command = $nextCommand
        instruction = $nextAction
    }
}
else {
    $null
}

$result = [pscustomobject]@{
    schema_version = 1
    mode = "pilot-passage-production-qualification-status"
    read_only = $true
    qualification_plan = [pscustomobject]@{
        path = $qualificationPlanPath
        sha256 = $qualificationPlanSha
        qualification_id = [string]$qualificationPlan.qualification_id
        bindings_healthy = $bindingsHealthy
        binding_errors = @($bindingErrors)
    }
    accuracy = [pscustomobject]@{
        complete = $accuracyComplete
        pass = $accuracyPassValue
        truth_crossings = $truthCrossings
        truth_target = $truthTarget
        truth_crossings_remaining = $truthCrossingsRemaining
        candidate_output_opened = $candidateOutputOpened
        full_acceptance_derived = $needsAcceptanceDerivation
        accepted_candidate_id = $acceptedCandidateId
        accepted_model_sha256 = $acceptedModelSha
        next_action = if ($accuracyPassed -or $accuracyFailed) { $null } else { [string]$status.next_action }
        next_command = if ($accuracyPassed -or $accuracyFailed) { $null } else { [string]$status.next_command }
    }
    runtime = [pscustomobject]@{
        parity = $parity
        parity_failure = $parityFailure
        short_contention_soak = $short
        short_contention_soak_failure = $shortFailure
        sustained_soak = $sustained
        sustained_soak_failure = $sustainedFailure
        evidence_integrity_healthy = $runtimeEvidenceIntegrityHealthy
        evidence_integrity_errors = @($runtimeEvidenceIntegrityErrors)
        terminal_failure = $runtimeFailedTerminal
        terminal_failure_stages = @($runtimeTerminalFailures)
        pass = $runtimePassed
    }
    live_binding = [pscustomobject]@{
        collection_state = [string]$status.collection_state
        state_healthy = [bool]$status.state_healthy
        audit_active = [bool]$status.audit_active
        next_in_scope_audit = $status.next_in_scope_audit
        readiness = $status.readiness
        candidate_id = [string]$status.production.candidate_id
        model_sha256 = [string]$status.production.model_sha256
        matches_policy = [bool]$status.production.matches_policy
        healthy = $liveBindingHealthy
        errors = @($liveBindingErrors)
    }
    production_qualified = $productionQualified
    next_action = $nextAction
    next_command = $nextCommand
    next_step = $nextStep
}

if ($Compact) {
    [pscustomobject]@{
        schema_version = 1
        mode = "pilot-passage-production-qualification-status-compact"
        read_only = $true
        production_qualified = $productionQualified
        next_action = $nextAction
        next_command = $nextCommand
        next_step = $nextStep
        accuracy = [pscustomobject]@{
            complete = $accuracyComplete
            pass = $accuracyPassValue
            truth_crossings = $truthCrossings
            truth_target = $truthTarget
            truth_crossings_remaining = $truthCrossingsRemaining
            candidate_output_opened = $candidateOutputOpened
            full_acceptance_derived = $needsAcceptanceDerivation
        }
        runtime = [pscustomobject]@{
            parity_verified = [bool]$parity.valid
            short_contention_verified = [bool]$short.valid
            sustained_verified = [bool]$sustained.valid
            evidence_integrity_healthy = $runtimeEvidenceIntegrityHealthy
            terminal_failure = $runtimeFailedTerminal
            terminal_failure_stages = @($runtimeTerminalFailures)
            pass = $runtimePassed
        }
        bindings = [pscustomobject]@{
            qualification_plan_healthy = $bindingsHealthy
            live_binding_healthy = $liveBindingHealthy
        }
        collection = [pscustomobject]@{
            state = [string]$status.collection_state
            state_healthy = [bool]$status.state_healthy
            audit_active = [bool]$status.audit_active
            next_in_scope_audit = $status.next_in_scope_audit
            storage_headroom = $status.readiness.storage_headroom
        }
    } | ConvertTo-Json -Depth 8
}
else {
    $result | ConvertTo-Json -Depth 12
}
