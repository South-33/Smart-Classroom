<#
.SYNOPSIS
Activate a frozen anonymous track-sequence Passage prospective policy.

.DESCRIPTION
This is the successor activation path for policy_family=
anonymous_track_sequence_pilot_v1. It verifies the frozen candidate, live
Passage model, paused opportunity boundary, and retired predecessor closure,
then delegates the recorder-only schedule transaction to
`jetson recorder-audit-from-policy`.

The Passage engine is never restarted. Any failure after recorder activation
pauses audits again and restores the explicit no-active-policy state.
#>
param(
    [Parameter(Mandatory = $true, Position = 0)]
    [string]$Policy,

    [switch]$PlanOnly
)

$ErrorActionPreference = "Stop"
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..\..\..")).Path
$python = Join-Path $repoRoot ".venv\Scripts\python.exe"
$policyHelper = Join-Path $PSScriptRoot "pilot_policy.ps1"
$transferScript = Join-Path $PSScriptRoot "pilot_recording_transfer.ps1"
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
    if ($LASTEXITCODE -ne 0) { throw "$FailureMessage (exit $LASTEXITCODE)" }
    $text = ($lines | ForEach-Object { [string]$_ }) -join "`n"
    if (-not $text.Trim()) { throw "$FailureMessage returned no JSON output." }
    try { return $text | ConvertFrom-Json }
    catch { throw "$FailureMessage returned invalid JSON: $($_.Exception.Message)" }
}

function Resolve-RepoReference {
    param([Parameter(Mandatory = $true)][string]$Path)
    $candidate = if ([System.IO.Path]::IsPathRooted($Path)) { $Path } else { Join-Path $repoRoot $Path }
    return (Resolve-Path -LiteralPath $candidate).Path
}

function Assert-LiveBinding {
    param(
        [Parameter(Mandatory = $true)]$Runtime,
        [Parameter(Mandatory = $true)]$Expected
    )
    foreach ($property in $Expected.PSObject.Properties) {
        $key = [string]$property.Name
        $actual = $Runtime.passage.$key
        $wanted = $property.Value
        if ($actual -ne $wanted) {
            throw "Live Passage binding drifted at ${key}: live=$actual expected=$wanted"
        }
    }
}

foreach ($required in @($python, $policyHelper, $transferScript, $jetsonHelper)) {
    if (-not (Test-Path -LiteralPath $required -PathType Leaf)) {
        throw "Required anonymous policy activation helper is missing: $required"
    }
}

. $policyHelper
$targetPolicyPath = Resolve-RepoReference $Policy
$frozenPrefix = (Resolve-Path -LiteralPath $frozenDir).Path.TrimEnd("\") + "\"
if (-not $targetPolicyPath.StartsWith($frozenPrefix, [System.StringComparison]::OrdinalIgnoreCase)) {
    throw "Activation target must be a frozen passage policy under $frozenDir"
}
$target = Get-Content -LiteralPath $targetPolicyPath -Raw -Encoding UTF8 | ConvertFrom-Json
$targetSha = (Get-FileHash -LiteralPath $targetPolicyPath -Algorithm SHA256).Hash.ToLowerInvariant()
if ([string]$target.policy_family -ne "anonymous_track_sequence_pilot_v1") {
    throw "Anonymous activation requires policy_family=anonymous_track_sequence_pilot_v1."
}
if (-not [bool]$target.created_before_capture) {
    throw "Anonymous activation policy must be frozen before capture."
}

$stateBefore = Get-PilotProspectivePolicyState -RepoRoot $repoRoot
if ([bool]$stateBefore.active) {
    throw "Refusing anonymous successor activation while another prospective policy is active."
}
$expectedClosure = Resolve-RepoReference ([string]$target.predecessor.collection_closure_path)
$actualPointerClosure = [System.IO.Path]::GetFullPath([string]$stateBefore.retirement_closure_path)
if ($expectedClosure -ne $actualPointerClosure) {
    throw "Inactive control-plane closure does not match the successor predecessor closure."
}
$expectedClosureSha = ([string]$target.predecessor.collection_closure_sha256).ToLowerInvariant()
$actualClosureSha = (Get-FileHash -LiteralPath $expectedClosure -Algorithm SHA256).Hash.ToLowerInvariant()
if ($actualClosureSha -ne $expectedClosureSha) {
    throw "Successor predecessor closure hash mismatch."
}

$configPath = Resolve-RepoReference ([string]$target.runtime_contract.production_config_path)
$configSha = (Get-FileHash -LiteralPath $configPath -Algorithm SHA256).Hash.ToLowerInvariant()
if ($configSha -ne ([string]$target.runtime_contract.production_config_sha256).ToLowerInvariant()) {
    throw "Root production config changed after the prospective policy was frozen."
}
$candidatePath = Resolve-RepoReference ([string]$target.candidate.path)
$candidateSha = (Get-FileHash -LiteralPath $candidatePath -Algorithm SHA256).Hash.ToLowerInvariant()
if ($candidateSha -ne ([string]$target.candidate.sha256).ToLowerInvariant()) {
    throw "Frozen Passage checkpoint changed after the prospective policy was frozen."
}

$runtimeEnvelope = Invoke-JsonNative -Command "powershell" -Arguments @(
    "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $transferScript, "runtime-status"
) -FailureMessage "Anonymous activation runtime boundary read failed"
$runtime = $runtimeEnvelope.runtime
Assert-LiveBinding -Runtime $runtime -Expected $target.runtime_contract.expected_live_binding

$opportunitySnapshot = Invoke-JsonNative -Command "powershell" -Arguments @(
    "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $transferScript, "opportunities"
) -FailureMessage "Anonymous activation opportunity boundary read failed"
$collector = $opportunitySnapshot.collector
$boundary = $target.opportunity_boundary
if ([bool]$collector.validation_audit_active -or [double]$collector.interval_seconds -ne 0.0) {
    throw "Recorder must be durably paused before anonymous policy activation."
}
if ([string]$collector.implementation_sha256 -ne [string]$target.collector_contract.implementation_sha256) {
    throw "Live recorder implementation does not match the frozen successor policy."
}
if ([string]$collector.source_file_sha256 -ne [string]$target.collector_contract.source_file_sha256) {
    throw "On-disk recorder source does not match the frozen successor policy."
}
if ([string]$collector.implementation_sha256 -ne [string]$collector.source_file_sha256) {
    throw "Recorder process/source provenance is unstable; restart would execute different bytes."
}
if ([string]$collector.boot_id -ne [string]$boundary.boot_id) {
    throw "Recorder boot id changed after the frozen opportunity boundary."
}
foreach ($key in @(
    "opportunity_count", "input_usable_count", "input_unavailable_count",
    "input_unknown_count", "operational_missed_count", "missed_count", "reset_count"
)) {
    if ([int64]$collector.$key -ne [int64]$boundary.$key) {
        throw "Opportunity boundary drift in ${key}: live=$($collector.$key) frozen=$($boundary.$key)"
    }
}
if (
    [int64]$opportunitySnapshot.ledger.row_count -ne [int64]$boundary.ledger_row_count -or
    [string]$opportunitySnapshot.ledger.sha256 -ne [string]$boundary.ledger_sha256
) {
    throw "Opportunity ledger changed after the successor policy was frozen."
}

$inbox = Invoke-JsonNative -Command "powershell" -Arguments @(
    "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $transferScript, "inbox"
) -FailureMessage "Anonymous activation audit inbox read failed"
$latestCompleted = [string](
    $inbox.sessions |
        Where-Object { [bool]$_.completed_for_disposition } |
        Sort-Object session_id |
        Select-Object -Last 1 -ExpandProperty session_id
)
if ($latestCompleted -ne [string]$target.prospective_boundary.last_pre_policy_session_id) {
    throw "Completed validation audit exists outside the frozen pre-policy boundary: latest=$latestCompleted"
}

$tempOpportunity = Join-Path ([System.IO.Path]::GetTempPath()) "smartcampus-anon-activate-$PID-$([guid]::NewGuid().ToString('N')).json"
try {
    $opportunitySnapshot | ConvertTo-Json -Depth 14 | Set-Content -LiteralPath $tempOpportunity -Encoding UTF8
    $opportunityCheck = Invoke-JsonNative -Command $python -Arguments @(
        "-m", $harnessModule,
        "audit-opportunity-status",
        "--snapshot", $tempOpportunity,
        "--policy", $targetPolicyPath
    ) -FailureMessage "Anonymous activation opportunity verification failed"
}
finally {
    Remove-Item -LiteralPath $tempOpportunity -Force -ErrorAction SilentlyContinue
}
if (-not [bool]$opportunityCheck.valid -or [int]$opportunityCheck.summary.scheduled_opportunity_count -ne 0) {
    throw "Frozen anonymous opportunity boundary is not clean: $(@($opportunityCheck.errors) -join '; ')"
}

$plan = [pscustomobject]@{
    schema_version = 1
    mode = "pilot-passage-anonymous-policy-activation"
    plan_only = [bool]$PlanOnly
    target_policy = [pscustomobject]@{ path = $targetPolicyPath; sha256 = $targetSha }
    predecessor = [pscustomobject]@{
        state = "inactive"
        retirement_closure_path = $expectedClosure
        retirement_closure_sha256 = $actualClosureSha
    }
    candidate = [pscustomobject]@{
        candidate_id = [string]$target.candidate.candidate_id
        sha256 = $candidateSha
    }
    boundary = [pscustomobject]@{
        latest_completed_audit = $latestCompleted
        collector_sha256 = [string]$collector.implementation_sha256
        collector_source_sha256 = [string]$collector.source_file_sha256
        opportunity_count = [int]$collector.opportunity_count
        ledger_row_count = [int]$opportunitySnapshot.ledger.row_count
    }
    schedule = [pscustomobject]@{
        duration_seconds = [double]$target.capture_contract.expected_duration_seconds
        interval_seconds = [double]$target.collection_schedule.audit_interval_seconds
        jitter_seconds = [double]$target.collection_schedule.audit_jitter_seconds
        saved_video_size = @($target.capture_contract.saved_video_size)
        local_utc_offset_minutes = [int]$target.collection_schedule.local_utc_offset_minutes
        iso_weekdays = @($target.collection_schedule.iso_weekdays)
        local_time_windows = @($target.collection_schedule.local_time_windows)
    }
}
if ($PlanOnly) {
    $plan | ConvertTo-Json -Depth 10
    exit 0
}

$remoteActivated = $false
try {
    $activationLines = @(& powershell -NoProfile -ExecutionPolicy Bypass -File $jetsonHelper recorder-audit-from-policy $targetPolicyPath)
    if ($LASTEXITCODE -ne 0) {
        throw "Jetson recorder-audit-from-policy failed (exit $LASTEXITCODE)."
    }
    $remoteActivated = $true

    $activeAfter = Set-PilotActiveProspectivePolicy -RepoRoot $repoRoot -PolicyPath $targetPolicyPath
    if ([string]$activeAfter.sha256 -ne $targetSha) {
        throw "Active prospective pointer did not bind the frozen anonymous policy."
    }

    $livePolicy = Invoke-JsonNative -Command "powershell" -Arguments @(
        "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $transferScript,
        "policy-status", "-Policy", $targetPolicyPath
    ) -FailureMessage "Anonymous post-activation recorder policy check failed"
    if (-not [bool]$livePolicy.conformant) {
        throw "Activated recorder policy does not match the frozen contract: $(@($livePolicy.mismatches) -join '; ')"
    }

    $runtimeAfterEnvelope = Invoke-JsonNative -Command "powershell" -Arguments @(
        "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $transferScript, "runtime-status"
    ) -FailureMessage "Anonymous post-activation runtime check failed"
    Assert-LiveBinding -Runtime $runtimeAfterEnvelope.runtime -Expected $target.runtime_contract.expected_live_binding

    $opportunityAfter = Invoke-JsonNative -Command "powershell" -Arguments @(
        "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $transferScript, "opportunities"
    ) -FailureMessage "Anonymous post-activation opportunity read failed"
    $tempAfter = Join-Path ([System.IO.Path]::GetTempPath()) "smartcampus-anon-post-$PID-$([guid]::NewGuid().ToString('N')).json"
    try {
        $opportunityAfter | ConvertTo-Json -Depth 14 | Set-Content -LiteralPath $tempAfter -Encoding UTF8
        $postCheck = Invoke-JsonNative -Command $python -Arguments @(
            "-m", $harnessModule,
            "audit-opportunity-status",
            "--snapshot", $tempAfter,
            "--policy", $targetPolicyPath
        ) -FailureMessage "Anonymous post-activation opportunity verification failed"
    }
    finally {
        Remove-Item -LiteralPath $tempAfter -Force -ErrorAction SilentlyContinue
    }
    if (-not [bool]$postCheck.valid) {
        throw "Opportunity ledger is invalid immediately after anonymous policy activation."
    }

    [pscustomobject]@{
        schema_version = 1
        mode = "pilot-passage-anonymous-policy-activation"
        activated = $true
        target_policy = [pscustomobject]@{ path = [string]$activeAfter.path; sha256 = [string]$activeAfter.sha256 }
        recorder_activation_output = @($activationLines)
        live_policy = $livePolicy
        runtime = [pscustomobject]@{
            mode = [string]$runtimeAfterEnvelope.runtime.passage.mode
            candidate_id = [string]$runtimeAfterEnvelope.runtime.passage.candidate_id
            model_sha256 = [string]$runtimeAfterEnvelope.runtime.passage.model_sha256
        }
        opportunity_status = $postCheck
    } | ConvertTo-Json -Depth 12
}
catch {
    if ($remoteActivated) {
        Write-Warning "Anonymous policy activation failed after recorder scheduling changed. Pausing audits and restoring no-active-policy state."
        & powershell -NoProfile -ExecutionPolicy Bypass -File $jetsonHelper recorder-audit-policy pause | Out-Null
        [void](Set-PilotNoActiveProspectivePolicy -RepoRoot $repoRoot -RetirementClosurePath $expectedClosure -Reason ([string]$stateBefore.reason))
    }
    throw
}
