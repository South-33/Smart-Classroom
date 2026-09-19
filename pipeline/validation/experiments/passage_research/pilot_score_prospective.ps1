<#
.SYNOPSIS
Open and score the closed prospective passage cohort exactly once per selection.

.DESCRIPTION
This is the only preferred guarded boundary for opening Passage candidate-derived
recording output. It refuses to run until the candidate-blind truth cutoff is
closed and score-ready. The Python planner chooses one terminal frozen truth
artifact per selection, preferring exhaustive upgrades that carry prior sampled
positive truth forward.

For each still-unscored selection the transaction restores/verifies frozen media,
fetches only the post-truth manifest/sample sidecar, writes one deterministic score
artifact, then replans. A retry after interruption skips already-valid scores.
Candidate output is never opened in -PlanOnly mode.
#>
param(
    [switch]$PlanOnly,
    [switch]$Compact,

    [string]$Media = "output/automatic_recordings",

    [Alias("frozen-dir")]
    [string]$FrozenDir = "pipeline/validation/experiments/passage_research/frozen",

    [string]$Policy = "",

    [Alias("remote-recording-root")]
    [string]$RemoteRecordingRoot = ""
)

$ErrorActionPreference = "Stop"
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..\..\..")).Path
$python = Join-Path $repoRoot ".venv\Scripts\python.exe"
$policyHelper = Join-Path $PSScriptRoot "pilot_policy.ps1"
$transferScript = Join-Path $PSScriptRoot "pilot_recording_transfer.ps1"
$linkagePacketScript = Join-Path $PSScriptRoot "pilot_prepare_linkage_review.ps1"
$harnessModule = "pipeline.validation.experiments.passage_research.pilot_auto_passage_harness"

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

function Get-ScorePlan {
    return Invoke-JsonNative -Command $python -Arguments @(
        "-m", $harnessModule,
        "prospective-score-plan",
        "--frozen-dir", $script:frozenRoot,
        "--policy", $script:policyPath
    ) -FailureMessage "Prospective score planning failed"
}

if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    throw "Python virtual environment is missing: $python"
}
foreach ($required in @($policyHelper, $transferScript, $linkagePacketScript)) {
    if (-not (Test-Path -LiteralPath $required -PathType Leaf)) {
        throw "Required prospective score helper is missing: $required"
    }
}

. $policyHelper
$policyPath = if ($Policy) {
    Resolve-RepoPath $Policy
}
else {
    [string](Get-PilotActiveProspectivePolicy -RepoRoot $repoRoot).path
}
$frozenRoot = Resolve-RepoPath $FrozenDir
$mediaRoot = Resolve-RepoPath $Media

$initialPlan = Get-ScorePlan
if ($PlanOnly) {
    if ($Compact) {
        [pscustomobject]@{
            schema_version = 1
            mode = "pilot-passage-score-prospective-compact"
            plan_only = $true
            candidate_output_opened = $false
            eligible = [bool]$initialPlan.eligible
            candidate_blind_truth_ready_for_scoring = [bool]$initialPlan.candidate_blind_truth_ready_for_scoring
            collection_closed = $null -ne $initialPlan.collection_closure
            pending_score_selection_count = [int]$initialPlan.pending_score_selection_count
            already_scored_selection_count = [int]$initialPlan.already_scored_selection_count
            pure_acquisition_fault_selection_count = [int]$initialPlan.pure_acquisition_fault_selection_count
            errors = @($initialPlan.errors)
            next_action = if ([bool]$initialPlan.eligible) {
                "score_closed_prospective_cohort_once"
            } else {
                "keep_candidate_output_closed"
            }
        } | ConvertTo-Json -Depth 6
        exit 0
    }
    [pscustomobject]@{
        schema_version = 1
        mode = "pilot-passage-score-prospective"
        plan_only = $true
        candidate_output_opened = $false
        plan = $initialPlan
    } | ConvertTo-Json -Depth 14
    exit 0
}
if ($Compact) {
    throw "-Compact is supported only with -PlanOnly for score-prospective."
}
if (-not [bool]$initialPlan.eligible) {
    throw "Refusing prospective score transaction: $(@($initialPlan.errors) -join '; ')"
}

$lockDir = Join-Path $repoRoot "output\passage_validation"
New-Item -ItemType Directory -Path $lockDir -Force | Out-Null
$lockPath = Join-Path $lockDir "prospective_score.lock"
$lockStream = $null
try {
    try {
        $lockStream = [System.IO.File]::Open(
            $lockPath,
            [System.IO.FileMode]::OpenOrCreate,
            [System.IO.FileAccess]::ReadWrite,
            [System.IO.FileShare]::None
        )
    }
    catch [System.IO.IOException] {
        throw "Another prospective score transaction is already running: $lockPath"
    }

    $scored = @()
    while ($true) {
        $plan = Get-ScorePlan
        if (-not [bool]$plan.eligible) {
            throw "Prospective score plan became ineligible: $(@($plan.errors) -join '; ')"
        }
        $tasks = @($plan.tasks)
        if ($tasks.Count -eq 0) { break }

        $task = $tasks[0]
        $selectionPath = [System.IO.Path]::GetFullPath([string]$task.selection.path)
        $truthPath = [System.IO.Path]::GetFullPath([string]$task.truth.path)
        $scoreOutput = [System.IO.Path]::GetFullPath([string]$task.score_output)

        $transferArgs = @(
            "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $transferScript,
            "live",
            "-Selection", $selectionPath,
            "-Truth", $truthPath,
            "-Media", $mediaRoot
        )
        if ($RemoteRecordingRoot) {
            $transferArgs += @("-RemoteRecordingRoot", $RemoteRecordingRoot)
        }
        $transfer = Invoke-JsonNative -Command "powershell" -Arguments $transferArgs -FailureMessage "Post-truth candidate-output fetch failed"

        $score = Invoke-JsonNative -Command $python -Arguments @(
            "-m", $harnessModule,
            "score-live",
            "--selection", $selectionPath,
            "--truth", $truthPath,
            "--media", $mediaRoot,
            "--output", $scoreOutput
        ) -FailureMessage "Prospective saved-candidate scoring failed"

        $scored += [pscustomobject]@{
            selection = $task.selection
            truth = $task.truth
            score_output = $scoreOutput
            score_sha256 = (Get-FileHash -LiteralPath $scoreOutput -Algorithm SHA256).Hash.ToLowerInvariant()
            session_ids = @($task.session_ids)
            fetched_file_count = @($transfer.files).Count
            summary = $score.score
        }
    }

    $acceptance = Invoke-JsonNative -Command $python -Arguments @(
        "-m", $harnessModule,
        "prospective-acceptance-status",
        "--frozen-dir", $frozenRoot,
        "--policy", $policyPath
    ) -FailureMessage "Post-score prospective acceptance status failed"

    $linkageTemplatePath = $null
    $linkageReviewPacket = $null
    if (-not [bool]$acceptance.linkage_review.complete -and @($acceptance.linkage_review.template.links).Count -gt 0) {
        $policySha = [string]$acceptance.policy.sha256
        $linkageTemplatePath = Join-Path $lockDir "prospective_linkage_review_$($policySha.Substring(0, 12)).json"
        $acceptance.linkage_review.template | ConvertTo-Json -Depth 16 | Set-Content -LiteralPath $linkageTemplatePath -Encoding UTF8
        $linkageReviewPacket = Invoke-JsonNative -Command "powershell" -Arguments @(
            "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $linkagePacketScript,
            "-Media", $mediaRoot,
            "-FrozenDir", $frozenRoot,
            "-Policy", $policyPath
        ) -FailureMessage "Prospective actor-linkage review packet preparation failed"
    }

    $nextAction = if ([bool]$acceptance.acceptance_complete) {
        if ([bool]$acceptance.pass) { "prospective_acceptance_passed" } else { "prospective_acceptance_failed" }
    }
    elseif ($null -ne $linkageTemplatePath) {
        "complete_exact_actor_linkage_review"
    }
    else {
        "inspect_incomplete_acceptance_status"
    }

    [pscustomobject]@{
        schema_version = 1
        mode = "pilot-passage-score-prospective"
        plan_only = $false
        candidate_output_opened = $true
        changed = $scored.Count -gt 0
        scored = $scored
        linkage_template_path = $linkageTemplatePath
        linkage_review_packet = $linkageReviewPacket
        acceptance = $acceptance
        next_action = $nextAction
    } | ConvertTo-Json -Depth 16
}
finally {
    if ($null -ne $lockStream) { $lockStream.Dispose() }
    Remove-Item -LiteralPath $lockPath -Force -ErrorAction SilentlyContinue
}
