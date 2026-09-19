<#
.SYNOPSIS
Move an active prospective Passage policy to an explicit paused/no-active state.

.DESCRIPTION
Use after a candidate-blind collection closure has been frozen and the recorder
audit schedule has already been paused. The closure must reference the exact
currently active policy SHA and require a new successor policy before resume.

This script never opens candidate output and never changes the Passage engine.
#>
param(
    [Parameter(Mandatory = $true, Position = 0)]
    [Alias("Closure")]
    [string]$ClosurePathArg,

    [switch]$PlanOnly
)

$ErrorActionPreference = "Stop"
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..\..\..")).Path
$policyHelper = Join-Path $PSScriptRoot "pilot_policy.ps1"
$transferScript = Join-Path $PSScriptRoot "pilot_recording_transfer.ps1"

function Resolve-RepoReference {
    param([Parameter(Mandatory = $true)][string]$Path)
    $candidate = if ([System.IO.Path]::IsPathRooted($Path)) { $Path } else { Join-Path $repoRoot $Path }
    return (Resolve-Path -LiteralPath $candidate).Path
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

foreach ($required in @($policyHelper, $transferScript)) {
    if (-not (Test-Path -LiteralPath $required -PathType Leaf)) {
        throw "Required prospective-policy deactivation helper is missing: $required"
    }
}

. $policyHelper
$active = Get-PilotActiveProspectivePolicy -RepoRoot $repoRoot
$closurePath = Resolve-RepoReference $ClosurePathArg
$closurePayload = Get-Content -LiteralPath $closurePath -Raw -Encoding UTF8 | ConvertFrom-Json
if ([string]($closurePayload.evidence_class) -ne "prospective validation-audit collection closure") {
    throw "Deactivation requires a prospective validation-audit collection closure."
}
if (
    [bool]$closurePayload.collection_after_boundary.validation_audits_enabled -or
    -not [bool]$closurePayload.collection_after_boundary.resume_requires_new_prospective_policy
) {
    throw "Closure does not require a paused recorder and a new successor policy before resume."
}
$closurePolicySha = ([string]($closurePayload.prospective_policy.sha256)).ToLowerInvariant()
if ($closurePolicySha -ne ([string]$active.sha256).ToLowerInvariant()) {
    throw "Closure policy SHA does not match the currently active prospective policy."
}

$live = Invoke-JsonNative -Command "powershell" -Arguments @(
    "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $transferScript,
    "policy-status", "-Policy", [string]$active.path
) -FailureMessage "Prospective-policy deactivation live recorder check failed"
if ([bool]$live.live.validation_audit_active -or [double]$live.live.interval_seconds -ne 0.0) {
    throw "Recorder audits must be durably paused before deactivating the prospective policy pointer."
}

$reason = [string]($closurePayload.reason)
if (-not $reason.Trim()) { $reason = "prospective cohort closed; successor policy required" }
$plan = [pscustomobject]@{
    schema_version = 1
    mode = "pilot-passage-deactivate-policy"
    plan_only = [bool]$PlanOnly
    active_policy = [pscustomobject]@{ path = [string]$active.path; sha256 = [string]$active.sha256 }
    closure = [pscustomobject]@{ path = $closurePath; sha256 = (Get-FileHash -LiteralPath $closurePath -Algorithm SHA256).Hash.ToLowerInvariant() }
    live = [pscustomobject]@{
        validation_audit_active = [bool]$live.live.validation_audit_active
        interval_seconds = [double]$live.live.interval_seconds
        schedule_persisted = [bool]$live.live.schedule_persisted
    }
    reason = $reason
}
if ($PlanOnly) {
    $plan | ConvertTo-Json -Depth 8
    exit 0
}

$inactive = Set-PilotNoActiveProspectivePolicy -RepoRoot $repoRoot -RetirementClosurePath $closurePath -Reason $reason
[pscustomobject]@{
    schema_version = 1
    mode = "pilot-passage-deactivate-policy"
    changed = $true
    closure = $plan.closure
    prospective_policy = $inactive
} | ConvertTo-Json -Depth 8
