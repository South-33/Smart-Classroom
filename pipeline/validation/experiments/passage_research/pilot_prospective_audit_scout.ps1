<#
.SYNOPSIS
Scout preserved V32 prospective audits for likely natural crossings without spending them as truth selections.

.DESCRIPTION
This is the fast lane for the fixed-truth-count prospective gate. It reads only
the active frozen policy, frozen preservation metadata, and already-fetched A/B
camera media. It never opens manifest.json, samples.jsonl, passage events,
tracks, identities, or any candidate-derived output.

Scouting is navigation only. It cannot exclude a quiet audit, prove crossing
absence, advance exhaustive truth, or change cohort membership. Its purpose is
to locate likely positives cheaply so only those sessions need immediate full
camera-only review while the 16-crossing target is still being accumulated.
#>
param(
    [string]$Media = "output/automatic_recordings",
    [Alias("frozen-dir")]
    [string]$FrozenDir = "pipeline/validation/experiments/passage_research/frozen",
    [string]$Policy = "",
    [Alias("output-root")]
    [string]$OutputRoot = "output/passage_validation",
    [Alias("batch-size")]
    [ValidateRange(0, 100000)]
    [int]$BatchSize = 0,
    [Alias("plan-only")]
    [switch]$PlanOnly
)

$ErrorActionPreference = "Stop"
$repoRoot = Resolve-Path (Join-Path $PSScriptRoot "..\..\..\..")
$python = Join-Path $repoRoot ".venv\Scripts\python.exe"
$harnessModule = "pipeline.validation.experiments.passage_research.pilot_auto_passage_harness"
. (Join-Path $PSScriptRoot "pilot_policy.ps1")

function Resolve-RepoPath {
    param([Parameter(Mandatory = $true)][string]$Path)
    if ([System.IO.Path]::IsPathRooted($Path)) { return [System.IO.Path]::GetFullPath($Path) }
    return [System.IO.Path]::GetFullPath((Join-Path $repoRoot $Path))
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

function Get-SessionStamp {
    param([Parameter(Mandatory = $true)][string]$SessionId)
    if ($SessionId -notmatch '^(\d{8})_(\d{6})_[A-Za-z0-9]+$') {
        throw "Cannot derive prospective scout artifact name from session ID: $SessionId"
    }
    return "$($Matches[1])_$($Matches[2])"
}

function Get-TextSha256Prefix {
    param(
        [Parameter(Mandatory = $true)][string]$Text,
        [ValidateRange(4, 64)][int]$Length = 12
    )
    $sha = [System.Security.Cryptography.SHA256]::Create()
    try {
        $bytes = [System.Text.Encoding]::UTF8.GetBytes($Text)
        $hex = -join ($sha.ComputeHash($bytes) | ForEach-Object { $_.ToString("x2") })
        return $hex.Substring(0, $Length)
    }
    finally {
        $sha.Dispose()
    }
}

function Get-FileSha256Prefix {
    param(
        [Parameter(Mandatory = $true)][string]$Path,
        [ValidateRange(4, 64)][int]$Length = 12
    )
    $hex = (Get-FileHash -Algorithm SHA256 -LiteralPath $Path).Hash.ToLowerInvariant()
    return $hex.Substring(0, $Length)
}

if (-not (Test-Path -LiteralPath $python -PathType Leaf)) { throw "Python virtual environment is missing: $python" }
$policyPath = if ($Policy) { Resolve-RepoPath $Policy } else { [string](Get-PilotActiveProspectivePolicy -RepoRoot $repoRoot).path }
$frozenRoot = Resolve-RepoPath $FrozenDir
$mediaRoot = Resolve-RepoPath $Media
$outputRootPath = Resolve-RepoPath $OutputRoot

$status = Invoke-JsonNative -Command $python -Arguments @(
    "-m", $harnessModule,
    "prospective-audit-status",
    "--frozen-dir", $frozenRoot,
    "--policy", $policyPath
) -FailureMessage "Prospective audit status failed"

if ([int]$status.summary.chain_error_count -ne 0) {
    throw "Refusing prospective scouting while the frozen evidence chain has errors."
}
if ([int]$status.summary.candidate_score_artifact_count -ne 0 -and -not [bool]$status.summary.candidate_blind_truth_ready_for_scoring) {
    throw "Refusing prospective scouting because candidate score artifacts exist before the blind truth gate is ready."
}

$contractViolations = @{}
if ($null -ne $status.capture_contract_violations) {
    foreach ($property in $status.capture_contract_violations.preserved_unselected_sessions.PSObject.Properties) {
        $contractViolations[$property.Name] = $property.Value
    }
}

$orderedEligible = @(
    $status.preserved_unselected_sessions |
        Where-Object {
            $sessionId = [string]$_.session_id
            $sessionId -and -not $contractViolations.ContainsKey($sessionId)
        } |
        Sort-Object -Property @{ Expression = { [string]$_.directory_local_started_at } }, @{ Expression = { [string]$_.session_id } }
)
$eligible = if ($BatchSize -gt 0) {
    @($orderedEligible | Select-Object -First $BatchSize)
} else {
    $orderedEligible
}

$plan = [pscustomobject]@{
    policy = $policyPath
    candidate_output_opened = $false
    changes_prospective_selection_state = $false
    authoritative_for_crossing_absence = $false
    preserved_unselected_session_count = [int]$status.summary.preserved_unselected_session_count
    capture_contract_violation_session_count = $contractViolations.Count
    selected_session_count = $eligible.Count
    selected_session_ids = @($eligible | ForEach-Object { [string]$_.session_id })
}

if ($PlanOnly -or -not $eligible.Count) {
    [pscustomobject]@{
        mode = "prospective-audit-scout"
        plan_only = [bool]$PlanOnly
        changed = $false
        plan = $plan
        candidate_window_count = 0
        candidate_session_ids = @()
        review_queue = @()
        groups = @()
        next_action = if ($eligible.Count) { "run_candidate_blind_scout" } else { "wait_for_preserved_in_scope_audits" }
    } | ConvertTo-Json -Depth 8
    exit 0
}

New-Item -ItemType Directory -Force -Path $outputRootPath | Out-Null
$groups = @()
$reviewQueue = @()
$candidateSessionIds = [System.Collections.Generic.HashSet[string]]::new()
$candidateWindowCount = 0

foreach ($group in ($eligible | Group-Object -Property preservation_path)) {
    $preservationPath = [System.IO.Path]::GetFullPath([string]$group.Name)
    if (-not (Test-Path -LiteralPath $preservationPath -PathType Leaf)) {
        throw "Prospective scout preservation artifact is missing: $preservationPath"
    }
    $rows = @($group.Group | Sort-Object -Property @{ Expression = { [string]$_.directory_local_started_at } }, @{ Expression = { [string]$_.session_id } })
    [string[]]$sessionIds = @($rows | ForEach-Object { [string]$_.session_id })
    $firstStamp = Get-SessionStamp $sessionIds[0]
    $lastStamp = Get-SessionStamp $sessionIds[-1]
    if ($BatchSize -gt 0) {
        # Bounded/debug runs may later expand their requested set, so keep their
        # cache identity tied to the exact requested sessions. Routine cycle uses
        # BatchSize=0 and gets a stable preservation-level cache below.
        $sessionSetKey = Get-TextSha256Prefix -Text ($sessionIds -join "`n")
        $outputDir = Join-Path $outputRootPath "prospective_audit_scout_${firstStamp}_${lastStamp}_${sessionSetKey}_v1"
    }
    else {
        # A preservation artifact is immutable. Its eligible session set can only
        # shrink as positives are spent, so cache the expensive camera decode by
        # preservation hash and let the harness return the still-unspent subset.
        $preservationKey = Get-FileSha256Prefix -Path $preservationPath
        $outputDir = Join-Path $outputRootPath "prospective_audit_scout_preservation_${preservationKey}_v2"
    }
    $args = @(
        "-m", $harnessModule,
        "positive-scout",
        "--preservation", $preservationPath,
        "--media", $mediaRoot,
        "--output-dir", $outputDir
    )
    foreach ($sessionId in $sessionIds) { $args += @("--session-id", $sessionId) }
    $packet = Invoke-JsonNative -Command $python -Arguments $args -FailureMessage "Prospective candidate-blind positive scout failed"
    $candidateWindowCount += [int]$packet.summary.candidate_window_count
    foreach ($session in $packet.sessions) {
        if (@($session.candidates).Count -gt 0) {
            $sessionId = [string]$session.session_id
            [void]$candidateSessionIds.Add($sessionId)
            foreach ($candidate in @($session.candidates)) {
                $sheet = $candidate.review_sheet
                $reviewQueue += [pscustomobject]@{
                    session_id = $sessionId
                    candidate_id = [string]$candidate.candidate_id
                    candidate_type = [string]$candidate.candidate_type
                    direction_hint = [string]$candidate.direction_hint
                    window_seconds = @($candidate.window_seconds)
                    center_seconds = [double]$candidate.center_seconds
                    rank_score = [double]$candidate.rank_score
                    review_sheet_path = if ($null -ne $sheet) { [string]$sheet.path } else { "" }
                    review_sheet_sha256 = if ($null -ne $sheet) { [string]$sheet.sha256 } else { "" }
                    next_command_after_visual_confirmation = ".\dev.ps1 validate pilot-passage freeze-positive -SessionId $sessionId -Crossing <entry|exit>:<start_seconds>:<end_seconds> -ConfirmVisibleCrossing"
                }
            }
        }
    }
    $groups += [pscustomobject]@{
        preservation = $preservationPath
        session_ids = $sessionIds
        output_dir = $outputDir
        candidate_window_count = [int]$packet.summary.candidate_window_count
        reused = [bool]$packet.reused
        packet = $packet
    }
}

$candidateIds = @($candidateSessionIds | Sort-Object)
$reviewQueue = @(
    $reviewQueue |
        Sort-Object -Property @{ Expression = { [string]$_.session_id } }, @{ Expression = { [double]$_.center_seconds } }, @{ Expression = { [string]$_.candidate_id } }
)
[pscustomobject]@{
    mode = "prospective-audit-scout"
    plan_only = $false
    changed = @($groups | Where-Object { -not [bool]$_.reused }).Count -gt 0
    plan = $plan
    candidate_window_count = $candidateWindowCount
    candidate_session_ids = $candidateIds
    review_queue = $reviewQueue
    groups = $groups
    next_action = if ($candidateIds.Count) {
        "Inspect the review_queue scout sheets. For each visually confirmed physical crossing, run .\dev.ps1 validate pilot-passage freeze-positive -SessionId <session_id> -Crossing <entry|exit>:<start_seconds>:<end_seconds> -ConfirmVisibleCrossing. freeze-positive prepares the blind single-session selection/template automatically when needed. Scouting alone is never truth."
    } else {
        "Keep preserving/scouting later audits. Zero scout candidates does not prove absence."
    }
} | ConvertTo-Json -Depth 12
