<#
.SYNOPSIS
Scout preserved prospective Passage audits for likely natural crossings without spending them as truth selections.

.DESCRIPTION
This is the fast lane for the fixed-truth-count prospective gate. It reads only
the active frozen policy, frozen preservation metadata, and already-fetched A/B
camera media. It never opens manifest.json, samples.jsonl, passage events,
tracks, identities, or any candidate-derived output.

Scouting is navigation only. It cannot exclude a quiet audit, prove crossing
absence, advance exhaustive truth, or change cohort membership. Its purpose is
to locate likely positives cheaply so only those sessions need immediate full
camera-only review while the frozen truth-count target is still being accumulated.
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
    [Alias("session-id")]
    [string]$SessionId = "",
    [Alias("reviewed-window-id")]
    [string[]]$ReviewedWindowId = @(),
    [Alias("launch-player")]
    [switch]$LaunchPlayer,
    [Alias("plan-only")]
    [switch]$PlanOnly
)

$ErrorActionPreference = "Stop"
$repoRoot = Resolve-Path (Join-Path $PSScriptRoot "..\..\..\..")
$python = Join-Path $repoRoot ".venv\Scripts\python.exe"
$harnessModule = "pipeline.validation.experiments.passage_research.pilot_auto_passage_harness"
. (Join-Path $PSScriptRoot "pilot_policy.ps1")

if ($LaunchPlayer -and -not $SessionId) {
    throw "LaunchPlayer requires one explicit -SessionId from the candidate-blind scout queue."
}
if ($LaunchPlayer -and $PlanOnly) {
    throw "LaunchPlayer cannot be combined with PlanOnly."
}
$ReviewedWindowId = @(
    $ReviewedWindowId |
        ForEach-Object { @([string]$_ -split '[,\s]+') } |
        Where-Object { $_ }
)
if ($ReviewedWindowId.Count -and -not $SessionId) {
    throw "ReviewedWindowId requires one explicit -SessionId from the scout queue."
}
if ($ReviewedWindowId.Count -and $PlanOnly) {
    throw "ReviewedWindowId cannot be combined with PlanOnly."
}
if ($ReviewedWindowId.Count -and $LaunchPlayer) {
    throw "ReviewedWindowId cannot be combined with LaunchPlayer; mark reviewed agent windows or launch the GUI, not both."
}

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
$productionConfigPath = Join-Path $repoRoot "config.json"
if (-not (Test-Path -LiteralPath $productionConfigPath -PathType Leaf)) {
    throw "Production config is missing: $productionConfigPath"
}
$productionConfig = Get-Content -LiteralPath $productionConfigPath -Raw -Encoding UTF8 | ConvertFrom-Json
if ([string]$productionConfig.model.topdown_pose_backend -ne "yolo_pose_frame") {
    throw "Prospective scout requires the root-config production yolo_pose_frame backend."
}
$productionPoseModel = Resolve-RepoPath ([string]$productionConfig.model.topdown_pose_model)
if (-not (Test-Path -LiteralPath $productionPoseModel -PathType Leaf)) {
    throw "Production pose model is missing: $productionPoseModel"
}
$productionPoseSha = (Get-FileHash -Algorithm SHA256 -LiteralPath $productionPoseModel).Hash.ToLowerInvariant()
$productionPoseKey = $productionPoseSha.Substring(0, 12)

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
            $rowSessionId = [string]$_.session_id
            $rowSessionId -and -not $contractViolations.ContainsKey($rowSessionId)
        } |
        Sort-Object -Property @{ Expression = { [string]$_.directory_local_started_at } }, @{ Expression = { [string]$_.session_id } }
)
$eligible = @(
    if ($SessionId) {
        $orderedEligible | Where-Object { [string]$_.session_id -eq $SessionId }
    } elseif ($BatchSize -gt 0) {
        $orderedEligible | Select-Object -First $BatchSize
    } else {
        $orderedEligible
    }
)
if ($SessionId -and -not $eligible.Count) {
    throw "Requested scout session is not currently preserved-unselected and eligible: $SessionId"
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
        scouted_session_count = $eligible.Count
        candidate_session_count = 0
        candidate_window_count = 0
        candidate_window_seconds = 0.0
        attention_review_session_count = 0
        attention_review_window_count = 0
        attention_review_window_seconds = 0.0
        visual_review_window_count = 0
        visual_review_window_seconds = 0.0
        visually_reviewed_window_count = 0
        invalid_review_progress_count = 0
        # Compatibility aliases for older cycle consumers. New code/docs use
        # visual_review_* because the reviewer may be an agent or a human.
        human_review_window_count = 0
        human_review_window_seconds = 0.0
        review_launch_count = 0
        candidate_session_ids = @()
        attention_review_session_ids = @()
        review_sessions = @()
        review_queue = @()
        attention_review_queue = @()
        groups = @()
        next_action = if ($eligible.Count) { "run_candidate_blind_scout" } else { "wait_for_preserved_in_scope_audits" }
    } | ConvertTo-Json -Depth 8
    exit 0
}

New-Item -ItemType Directory -Force -Path $outputRootPath | Out-Null
$groups = @()
$reviewQueue = @()
$attentionReviewQueue = @()
$candidateSessionIds = [System.Collections.Generic.HashSet[string]]::new()
$attentionReviewSessionIds = [System.Collections.Generic.HashSet[string]]::new()
$candidateWindowCount = 0
$reviewPlayer = $null
$cacheHitCount = 0
$cacheMissCount = 0
$visuallyReviewedWindowCount = 0
$invalidReviewProgressCount = 0
$reviewProgressUpdated = $false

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
        $outputDir = Join-Path $outputRootPath "prospective_audit_scout_${firstStamp}_${lastStamp}_${sessionSetKey}_${productionPoseKey}_v5"
    }
    else {
        # A preservation artifact is immutable. Its eligible session set can only
        # shrink as positives are spent, so cache the expensive camera decode by
        # preservation hash and let the harness return the still-unspent subset.
        $preservationKey = Get-FileSha256Prefix -Path $preservationPath
        $outputDir = Join-Path $outputRootPath "prospective_audit_scout_preservation_${preservationKey}_${productionPoseKey}_v6"
    }
    $packetIndex = Join-Path $outputDir "index.json"
    $preservationSha = (Get-FileHash -Algorithm SHA256 -LiteralPath $preservationPath).Hash.ToLowerInvariant()
    $packet = $null
    $cacheValid = $false
    if (Test-Path -LiteralPath $packetIndex -PathType Leaf) {
        try {
            $cached = Get-Content -LiteralPath $packetIndex -Raw | ConvertFrom-Json
            $cachedSessionIds = @($cached.sessions | ForEach-Object { [string]$_.session_id })
            $requestedSessionsPresent = @($sessionIds | Where-Object { $cachedSessionIds -notcontains $_ }).Count -eq 0
            $cacheValid = (
                ([string]$cached.selection.sha256).ToLowerInvariant() -eq $preservationSha -and
                ([string]$cached.parameters.pose_fallback_model.sha256).ToLowerInvariant() -eq $productionPoseSha -and
                $requestedSessionsPresent
            )
            if ($cacheValid) {
                foreach ($cachedSession in @($cached.sessions | Where-Object { $sessionIds -contains [string]$_.session_id })) {
                    foreach ($candidate in @($cachedSession.candidates)) {
                        $sheetPath = [string]$candidate.review_sheet.path
                        $sheetSha = ([string]$candidate.review_sheet.sha256).ToLowerInvariant()
                        if (-not $sheetPath -or -not (Test-Path -LiteralPath $sheetPath -PathType Leaf)) {
                            $cacheValid = $false
                            break
                        }
                        if ((Get-FileHash -Algorithm SHA256 -LiteralPath $sheetPath).Hash.ToLowerInvariant() -ne $sheetSha) {
                            $cacheValid = $false
                            break
                        }
                    }
                    if (-not $cacheValid) { break }
                }
            }
            if ($cacheValid) { $packet = $cached }
        }
        catch {
            $cacheValid = $false
            $packet = $null
        }
    }
    if ($cacheValid) {
        $cacheHitCount += 1
    }
    else {
        $cacheMissCount += 1
        $args = @(
            "-m", $harnessModule,
            "positive-scout",
            "--preservation", $preservationPath,
            "--media", $mediaRoot,
            "--output-dir", $outputDir,
            "--pose-fallback-model", $productionPoseModel
        )
        foreach ($groupSessionId in $sessionIds) { $args += @("--session-id", $groupSessionId) }
        $packet = Invoke-JsonNative -Command $python -Arguments $args -FailureMessage "Prospective candidate-blind positive scout failed"
    }
    $packetSessions = @($packet.sessions | Where-Object { $sessionIds -contains [string]$_.session_id })
    $packetIndexSha = (Get-FileHash -Algorithm SHA256 -LiteralPath $packetIndex).Hash.ToLowerInvariant()
    $groupCandidateWindowCount = [int](
        @($packetSessions | ForEach-Object { @($_.candidates).Count } | Measure-Object -Sum).Sum
    )
    $candidateWindowCount += $groupCandidateWindowCount
    foreach ($session in $packetSessions) {
        $packetSessionId = [string]$session.session_id
        if ($ReviewedWindowId.Count -and $packetSessionId -eq $SessionId) {
            $markArgs = @(
                "-m", $harnessModule,
                "positive-review-player",
                "--selection", $preservationPath,
                "--positive-review-index", $packetIndex,
                "--media", $mediaRoot,
                "--session-id", $packetSessionId,
                "--include-attention-review"
            )
            foreach ($reviewedId in $ReviewedWindowId) {
                $markArgs += @("--mark-reviewed", [string]$reviewedId)
            }
            [void](Invoke-JsonNative -Command $python -Arguments $markArgs -FailureMessage "Prospective agent scout review checkpoint failed")
            $reviewProgressUpdated = $true
        }
        $reviewProgressPath = Join-Path (Join-Path $outputDir "positive_review_progress") "$packetSessionId.json"
        $reviewedWindowIds = [System.Collections.Generic.HashSet[string]]::new([System.StringComparer]::Ordinal)
        if (Test-Path -LiteralPath $reviewProgressPath -PathType Leaf) {
            $progressValid = $false
            try {
                $progressJson = Get-Content -LiteralPath $reviewProgressPath -Raw | ConvertFrom-Json
                $progressValid = (
                    [int]$progressJson.schema_version -eq 1 -and
                    [string]$progressJson.mode -eq "positive_review_progress_v1" -and
                    $progressJson.authoritative_for_truth -eq $false -and
                    $progressJson.authoritative_for_crossing_absence -eq $false -and
                    $progressJson.candidate_output_opened -eq $false -and
                    $progressJson.changes_prospective_selection_state -eq $false -and
                    ([string]$progressJson.selection_sha256).ToLowerInvariant() -eq ([string]$packet.selection.sha256).ToLowerInvariant() -and
                    ([string]$progressJson.positive_review_index_sha256).ToLowerInvariant() -eq $packetIndexSha -and
                    [string]$progressJson.session_id -eq $packetSessionId
                )
                if ($progressValid) {
                    foreach ($reviewedId in @($progressJson.reviewed_candidate_ids)) {
                        if ([string]$reviewedId) { [void]$reviewedWindowIds.Add([string]$reviewedId) }
                    }
                }
            }
            catch {
                $progressValid = $false
            }
            if (-not $progressValid) { $invalidReviewProgressCount += 1 }
        }
        $primaryCenters = @($session.candidates | ForEach-Object { [double]$_.center_seconds })
        if (@($session.candidates).Count -gt 0) {
            [void]$candidateSessionIds.Add($packetSessionId)
            foreach ($candidate in @($session.candidates)) {
                $sheet = $candidate.review_sheet
                $window = @($candidate.window_seconds)
                $zoomDir = "output/passage_validation/agent_zoom/$packetSessionId/$([string]$candidate.candidate_id)"
                $zoomCommand = if ($window.Count -eq 2) {
                    ".\dev.ps1 validate video zoom --session output/automatic_recordings/$packetSessionId --start $([double]$window[0]) --end $([double]$window[1]) --center $([double]$candidate.center_seconds) --frames 24 --focus-seconds 2 --output-dir $zoomDir"
                } else { $null }
                if ($reviewedWindowIds.Contains([string]$candidate.candidate_id)) {
                    $visuallyReviewedWindowCount += 1
                    continue
                }
                $reviewQueue += [pscustomobject]@{
                    session_id = $packetSessionId
                    candidate_id = [string]$candidate.candidate_id
                    candidate_type = [string]$candidate.candidate_type
                    direction_hint = [string]$candidate.direction_hint
                    window_seconds = @($candidate.window_seconds)
                    center_seconds = [double]$candidate.center_seconds
                    rank_score = [double]$candidate.rank_score
                    review_root = $outputDir
                    review_sheet_path = if ($null -ne $sheet) { [string]$sheet.path } else { "" }
                    review_sheet_sha256 = if ($null -ne $sheet) { [string]$sheet.sha256 } else { "" }
                    agent_zoom_command = $zoomCommand
                    review_player_command = ".\dev.ps1 validate pilot-passage prospective-scout -SessionId $packetSessionId -LaunchPlayer"
                    review_progress_path = $reviewProgressPath
                    next_command_after_visual_confirmation = ".\dev.ps1 validate pilot-passage freeze-positive -SessionId $packetSessionId -Crossing <entry|exit>:<start_seconds>:<end_seconds> -ConfirmVisibleCrossing"
                }
            }
        }
        $poseReviewConfidence = [double]$packet.parameters.pose_review_confidence
        $pairLagSeconds = [double]$packet.parameters.pair_lag_seconds
        $keptAttentionCenters = [System.Collections.Generic.List[double]]::new()
        $attentionIndex = 0
        foreach ($attention in @($session.single_side_attention)) {
            $poseConfidence = [double]$attention.pose_person_confidence
            if ($poseConfidence -lt $poseReviewConfidence) { continue }
            $center = [double]$attention.time_seconds
            $nearPrimary = @($primaryCenters | Where-Object { [math]::Abs([double]$_ - $center) -le 4.0 }).Count -gt 0
            $nearAttention = @($keptAttentionCenters | Where-Object { [math]::Abs([double]$_ - $center) -le 4.0 }).Count -gt 0
            if ($nearPrimary -or $nearAttention) { continue }
            $attentionIndex += 1
            $keptAttentionCenters.Add($center)
            $attentionId = "A$($attentionIndex.ToString('000'))"
            $attentionStart = [math]::Round([math]::Max(0.0, $center - $pairLagSeconds), 3)
            $attentionEnd = [math]::Round($center + $pairLagSeconds, 3)
            $zoomDir = "output/passage_validation/agent_zoom/$packetSessionId/$attentionId"
            if ($reviewedWindowIds.Contains($attentionId)) {
                $visuallyReviewedWindowCount += 1
                continue
            }
            [void]$attentionReviewSessionIds.Add($packetSessionId)
            $attentionReviewQueue += [pscustomobject]@{
                session_id = $packetSessionId
                attention_id = $attentionId
                review_type = "single_side_visual_motion_attention"
                direction_hint = "unknown"
                window_seconds = @($attentionStart, $attentionEnd)
                center_seconds = $center
                attention_side = [string]$attention.side
                motion_strength = [double]$attention.strength
                pose_person_confidence = $poseConfidence
                opposite_pose_person_confidence = [double]$attention.opposite_pose_person_confidence
                agent_zoom_command = ".\dev.ps1 validate video zoom --session output/automatic_recordings/$packetSessionId --start $attentionStart --end $attentionEnd --center $center --frames 24 --focus-seconds 2 --output-dir $zoomDir"
                review_player_command = ".\dev.ps1 validate pilot-passage prospective-scout -SessionId $packetSessionId -LaunchPlayer"
                review_progress_path = $reviewProgressPath
                next_command_after_visual_confirmation = ".\dev.ps1 validate pilot-passage freeze-positive -SessionId $packetSessionId -Crossing <entry|exit>:<start_seconds>:<end_seconds> -ConfirmVisibleCrossing"
                truth_warning = "navigation only; one-sided activity is not a crossing claim"
            }
        }
    }
    if ($LaunchPlayer -and ($sessionIds -contains $SessionId)) {
        $reviewPlayer = Invoke-JsonNative -Command $python -Arguments @(
            "-m", $harnessModule,
            "positive-review-player",
            "--selection", $preservationPath,
            "--positive-review-index", $packetIndex,
            "--media", $mediaRoot,
            "--session-id", $SessionId,
            "--include-attention-review"
        ) -FailureMessage "Prospective preservation-bound exact-source positive review player failed"
    }
    $groups += [pscustomobject]@{
        preservation = $preservationPath
        session_ids = $sessionIds
        output_dir = $outputDir
        candidate_window_count = $groupCandidateWindowCount
        reused = [bool]($cacheValid -or $packet.reused)
        cache_hit = $cacheValid
        packet = $packet
    }
}

$candidateIds = @($candidateSessionIds | Sort-Object)
$reviewQueue = @(
    $reviewQueue |
        Sort-Object -Property @{ Expression = { [string]$_.session_id } }, @{ Expression = { [double]$_.center_seconds } }, @{ Expression = { [string]$_.candidate_id } }
)
$attentionReviewQueue = @(
    $attentionReviewQueue |
        Sort-Object -Property @{ Expression = { [string]$_.session_id } }, @{ Expression = { [double]$_.center_seconds } }, @{ Expression = { [string]$_.attention_id } }
)
$candidateWindowSeconds = [double](
    @(
        $reviewQueue | ForEach-Object {
            $window = @($_.window_seconds)
            if ($window.Count -eq 2) {
                [math]::Max(0.0, [double]$window[1] - [double]$window[0])
            }
        }
    ) | Measure-Object -Sum | Select-Object -ExpandProperty Sum
)
$attentionReviewWindowSeconds = [double](
    @(
        $attentionReviewQueue | ForEach-Object {
            $window = @($_.window_seconds)
            if ($window.Count -eq 2) {
                [math]::Max(0.0, [double]$window[1] - [double]$window[0])
            }
        }
    ) | Measure-Object -Sum | Select-Object -ExpandProperty Sum
)
$visualReviewQueue = @($reviewQueue) + @($attentionReviewQueue)
$reviewSessions = @(
    $visualReviewQueue |
        Group-Object -Property session_id |
        Sort-Object -Property Name |
        ForEach-Object {
            $rows = @($_.Group | Sort-Object -Property @{ Expression = { [double]$_.center_seconds } })
            $sessionWindowSeconds = [double](
                @(
                    $rows | ForEach-Object {
                        $window = @($_.window_seconds)
                        if ($window.Count -eq 2) {
                            [math]::Max(0.0, [double]$window[1] - [double]$window[0])
                        }
                    }
                ) | Measure-Object -Sum | Select-Object -ExpandProperty Sum
            )
            [pscustomobject]@{
                session_id = [string]$_.Name
                candidate_count = @($rows | Where-Object { $null -ne $_.candidate_id }).Count
                attention_review_count = @($rows | Where-Object { $null -ne $_.attention_id }).Count
                review_window_count = $rows.Count
                review_window_seconds = [math]::Round($sessionWindowSeconds, 3)
                candidate_ids = @($rows | Where-Object { $null -ne $_.candidate_id } | ForEach-Object { [string]$_.candidate_id })
                attention_ids = @($rows | Where-Object { $null -ne $_.attention_id } | ForEach-Object { [string]$_.attention_id })
                direction_hints = @($rows | ForEach-Object { [string]$_.direction_hint })
                windows_seconds = @($rows | ForEach-Object { @($_.window_seconds) })
                agent_review_paths = @($rows | Where-Object { $_.review_sheet_path } | ForEach-Object { [string]$_.review_sheet_path })
                agent_zoom_commands = @($rows | Where-Object { $_.agent_zoom_command } | ForEach-Object { [string]$_.agent_zoom_command })
                review_player_command = [string]$rows[0].review_player_command
            }
        }
)
[pscustomobject]@{
    mode = "prospective-audit-scout"
    plan_only = $false
    changed = (@($groups | Where-Object { -not [bool]$_.reused }).Count -gt 0) -or $reviewProgressUpdated
    plan = $plan
    scouted_session_count = $eligible.Count
    candidate_session_count = $candidateIds.Count
    candidate_window_count = $candidateWindowCount
    candidate_window_seconds = [math]::Round($candidateWindowSeconds, 3)
    attention_review_session_count = $attentionReviewSessionIds.Count
    attention_review_window_count = $attentionReviewQueue.Count
    attention_review_window_seconds = [math]::Round($attentionReviewWindowSeconds, 3)
    visual_review_window_count = $reviewQueue.Count + $attentionReviewQueue.Count
    visual_review_window_seconds = [math]::Round($candidateWindowSeconds + $attentionReviewWindowSeconds, 3)
    human_review_window_count = $reviewQueue.Count + $attentionReviewQueue.Count
    human_review_window_seconds = [math]::Round($candidateWindowSeconds + $attentionReviewWindowSeconds, 3)
    review_launch_count = $reviewSessions.Count
    cache_hit_group_count = $cacheHitCount
    cache_miss_group_count = $cacheMissCount
    visually_reviewed_window_count = $visuallyReviewedWindowCount
    invalid_review_progress_count = $invalidReviewProgressCount
    candidate_session_ids = $candidateIds
    attention_review_session_ids = @($attentionReviewSessionIds | Sort-Object)
    review_sessions = $reviewSessions
    review_queue = $reviewQueue
    attention_review_queue = $attentionReviewQueue
    review_player = $reviewPlayer
    groups = $groups
    next_action = if ($reviewSessions.Count) {
        "Inspect each primary review_sheet_path directly. For attention-only or ambiguous windows, run agent_zoom_command and inspect the rendered page. If the synchronized camera pixels visibly confirm a physical crossing, run next_command_after_visual_confirmation with exact direction/start/end. -LaunchPlayer is an optional desktop fallback. Scouting and navigation artifacts alone are never truth."
    } else {
        "Keep preserving/scouting later audits. Zero scout candidates does not prove absence."
    }
} | ConvertTo-Json -Depth 12
