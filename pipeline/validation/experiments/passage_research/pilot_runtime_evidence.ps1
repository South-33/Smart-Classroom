function Write-PilotRuntimeImmutableJson {
    param(
        [Parameter(Mandatory = $true)][string]$Path,
        [Parameter(Mandatory = $true)]$Payload
    )
    if (Test-Path -LiteralPath $Path) {
        throw "Refusing to rewrite frozen runtime qualification receipt: $Path"
    }
    $parent = Split-Path -Parent $Path
    if ($parent) {
        New-Item -ItemType Directory -Force -Path $parent | Out-Null
    }
    $utf8NoBom = New-Object System.Text.UTF8Encoding($false)
    $rendered = ($Payload | ConvertTo-Json -Depth 12) + "`n"
    [System.IO.File]::WriteAllText($Path, $rendered, $utf8NoBom)
}

function Resolve-PilotRuntimeEvidencePath {
    param(
        [Parameter(Mandatory = $true)][string]$RepoRoot,
        [string]$RelativePath
    )
    if (-not $RelativePath) { return $null }
    if ([System.IO.Path]::IsPathRooted($RelativePath)) {
        return $RelativePath
    }
    return Join-Path $RepoRoot ($RelativePath.Replace("/", "\"))
}

function Test-PilotRuntimeEvidenceReference {
    param(
        [Parameter(Mandatory = $true)][string]$RepoRoot,
        [AllowNull()]$Reference
    )
    if (
        $null -eq $Reference -or
        [string]::IsNullOrWhiteSpace([string]$Reference.path) -or
        [string]::IsNullOrWhiteSpace([string]$Reference.sha256)
    ) {
        return [pscustomobject]@{
            valid = $false
            path = $null
            error = "evidence reference is incomplete"
        }
    }
    $path = Resolve-PilotRuntimeEvidencePath -RepoRoot $RepoRoot -RelativePath ([string]$Reference.path)
    if (-not $path -or -not (Test-Path -LiteralPath $path -PathType Leaf)) {
        return [pscustomobject]@{
            valid = $false
            path = $path
            error = "evidence file is missing"
        }
    }
    $actual = (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash.ToLowerInvariant()
    $expected = ([string]$Reference.sha256).ToLowerInvariant()
    return [pscustomobject]@{
        valid = [bool]($actual -eq $expected)
        path = $path
        sha256 = $actual
        error = if ($actual -eq $expected) { $null } else { "evidence SHA does not match receipt" }
    }
}

function Get-PilotRuntimeReceiptStatus {
    param(
        [Parameter(Mandatory = $true)][string]$Path,
        [Parameter(Mandatory = $true)][string]$ExpectedMode,
        [string]$ExpectedStage = "",
        [ValidateSet("pass", "fail")][string]$ExpectedOutcome = "pass",
        [Parameter(Mandatory = $true)][string]$RepoRoot,
        [Parameter(Mandatory = $true)]$QualificationPlan,
        [Parameter(Mandatory = $true)][string]$QualificationPlanSha,
        [Parameter(Mandatory = $true)][string]$CandidateId,
        [Parameter(Mandatory = $true)][string]$ModelSha
    )
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) {
        return [pscustomobject]@{
            complete = $false
            valid = $false
            path = $Path
            errors = @()
            evidence = @()
        }
    }

    try {
        $payload = Get-Content -LiteralPath $Path -Raw -Encoding UTF8 | ConvertFrom-Json
    }
    catch {
        return [pscustomobject]@{
            complete = $true
            valid = $false
            path = $Path
            sha256 = (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant()
            errors = @("receipt JSON is invalid: $($_.Exception.Message)")
            evidence = @()
        }
    }

    $errors = [System.Collections.Generic.List[string]]::new()
    if ([int]$payload.schema_version -ne 1) {
        $errors.Add("receipt schema_version is not 1")
    }
    if ([string]$payload.mode -ne $ExpectedMode) {
        $errors.Add("receipt mode is not $ExpectedMode")
    }
    if ([string]$payload.qualification_id -ne [string]$QualificationPlan.qualification_id) {
        $errors.Add("receipt qualification_id does not match frozen plan")
    }
    if ([string]$payload.qualification_plan_sha256 -ne $QualificationPlanSha) {
        $errors.Add("receipt qualification-plan SHA does not match")
    }
    if ([string]$payload.candidate_id -ne $CandidateId) {
        $errors.Add("receipt candidate_id does not match production candidate")
    }
    if (([string]$payload.model_sha256).ToLowerInvariant() -ne $ModelSha.ToLowerInvariant()) {
        $errors.Add("receipt model SHA does not match production candidate")
    }
    if ($ExpectedOutcome -eq "pass") {
        if ($payload.pass -eq $false -or $payload.passed -ne $true) {
            $errors.Add("receipt does not declare a passing result")
        }
    }
    elseif ($payload.passed -ne $false) {
        $errors.Add("receipt does not declare a failing result")
    }
    if ($ExpectedStage -and [string]$payload.stage -ne $ExpectedStage) {
        $errors.Add("receipt stage does not match $ExpectedStage")
    }

    $evidenceStatuses = [System.Collections.Generic.List[object]]::new()
    if ($ExpectedMode -in @("passage-runtime-parity-pass", "passage-runtime-parity-fail")) {
        if ($ExpectedOutcome -eq "pass" -and [int]$payload.comparison.mismatch_count -ne 0) {
            $errors.Add("passing parity receipt contains nonzero mismatches")
        }
        if ($ExpectedOutcome -eq "fail" -and [int]$payload.comparison.mismatch_count -le 0) {
            $errors.Add("failing parity receipt does not contain a mismatch")
        }
        if ([math]::Abs([double]$payload.probability_tolerance - [double]$QualificationPlan.parity_gate.probability_absolute_tolerance) -gt 1e-12) {
            $errors.Add("parity receipt probability tolerance differs from frozen plan")
        }
        foreach ($reference in @($payload.laptop_probe, $payload.jetson_probe, $payload.comparison)) {
            $status = Test-PilotRuntimeEvidenceReference -RepoRoot $RepoRoot -Reference $reference
            $evidenceStatuses.Add($status)
            if (-not [bool]$status.valid) {
                $errors.Add([string]$status.error)
            }
        }
        $comparisonPath = Resolve-PilotRuntimeEvidencePath -RepoRoot $RepoRoot -RelativePath ([string]$payload.comparison.path)
        if ($comparisonPath -and (Test-Path -LiteralPath $comparisonPath -PathType Leaf)) {
            try {
                $comparisonPayload = Get-Content -LiteralPath $comparisonPath -Raw -Encoding UTF8 | ConvertFrom-Json
                if ($ExpectedOutcome -eq "pass") {
                    if (-not [bool]$comparisonPayload.passed -or [int]$comparisonPayload.mismatch_count -ne 0) {
                        $errors.Add("underlying parity comparison is not passing")
                    }
                }
                elseif ([bool]$comparisonPayload.passed -or [int]$comparisonPayload.mismatch_count -le 0) {
                    $errors.Add("underlying parity comparison is not failing")
                }
            }
            catch {
                $errors.Add("underlying parity comparison JSON is invalid")
            }
        }
    }
    else {
        $stagePlan = if ($ExpectedStage -eq "short") {
            $QualificationPlan.short_contention_gate
        }
        elseif ($ExpectedStage -eq "sustained") {
            $QualificationPlan.sustained_gate
        }
        else {
            $null
        }
        $expectedDurationSeconds = if ($null -eq $stagePlan) {
            $null
        }
        elseif ($null -ne $stagePlan.duration_seconds) {
            [double]$stagePlan.duration_seconds
        }
        else {
            [double]$stagePlan.duration_hours * 3600.0
        }
        $stageContract = $payload.stage_contract
        if ($null -eq $stagePlan) {
            $errors.Add("soak receipt has no recognized expected stage")
        }
        if ($null -eq $stageContract) {
            $errors.Add("soak receipt is missing the frozen stage contract")
        }
        elseif ($null -ne $stagePlan) {
            foreach ($numericField in @(
                [pscustomobject]@{ name = "duration_seconds"; expected = $expectedDurationSeconds },
                [pscustomobject]@{ name = "interval_seconds"; expected = [double]$stagePlan.interval_seconds },
                [pscustomobject]@{ name = "startup_grace_seconds"; expected = [double]$stagePlan.startup_grace_seconds },
                [pscustomobject]@{ name = "recording_stress_fps"; expected = [double]$stagePlan.recording_stress_fps }
            )) {
                $actual = $stageContract.([string]$numericField.name)
                if ($null -eq $actual -or [math]::Abs([double]$actual - [double]$numericField.expected) -gt 1e-9) {
                    $errors.Add("soak receipt stage contract $([string]$numericField.name) differs from frozen plan")
                }
            }
            if ([string]$stageContract.expect_passage -ne [string]$stagePlan.expect_passage) {
                $errors.Add("soak receipt stage contract expect_passage differs from frozen plan")
            }
            if ([bool]$stageContract.require_all_runner_gates -ne [bool]$stagePlan.require_all_runner_gates) {
                $errors.Add("soak receipt stage contract require_all_runner_gates differs from frozen plan")
            }
        }
        $status = Test-PilotRuntimeEvidenceReference -RepoRoot $RepoRoot -Reference $payload.evidence
        $evidenceStatuses.Add($status)
        if (-not [bool]$status.valid) {
            $errors.Add([string]$status.error)
        }
        $evidencePath = Resolve-PilotRuntimeEvidencePath -RepoRoot $RepoRoot -RelativePath ([string]$payload.evidence.path)
        if ($evidencePath -and (Test-Path -LiteralPath $evidencePath -PathType Leaf)) {
            try {
                $soakPayload = Get-Content -LiteralPath $evidencePath -Raw -Encoding UTF8 | ConvertFrom-Json
                $gateProperties = @()
                if ($null -ne $soakPayload.gates) {
                    $gateProperties = @($soakPayload.gates.psobject.Properties)
                }
                $failedGates = @(
                    $gateProperties |
                        Where-Object { $_.Value -ne $true } |
                        ForEach-Object { [string]$_.Name }
                )
                if ($gateProperties.Count -eq 0) {
                    $errors.Add("underlying soak evidence has no runner gates")
                }
                if ($null -ne $stagePlan) {
                    if ([double]$soakPayload.duration_seconds -lt ([double]$expectedDurationSeconds - 0.05)) {
                        $errors.Add("underlying soak duration is shorter than the frozen stage duration")
                    }
                    if ([math]::Abs([double]$soakPayload.startup_grace_seconds - [double]$stagePlan.startup_grace_seconds) -gt 0.001) {
                        $errors.Add("underlying soak startup grace differs from frozen stage")
                    }
                    if ([string]$soakPayload.optional_features.passage_expectation -ne [string]$stagePlan.expect_passage) {
                        $errors.Add("underlying soak Passage expectation differs from frozen stage")
                    }
                    $expectedStressFps = [double]$stagePlan.recording_stress_fps
                    if ($expectedStressFps -gt 0.0) {
                        if (
                            $null -eq $soakPayload.extra_recording_stress -or
                            [math]::Abs([double]$soakPayload.extra_recording_stress.target_fps - $expectedStressFps) -gt 0.001
                        ) {
                            $errors.Add("underlying soak recording stress differs from frozen stage")
                        }
                    }
                    elseif ($null -ne $soakPayload.extra_recording_stress) {
                        $errors.Add("underlying soak includes recording stress not allowed by frozen stage")
                    }
                }
                if ($ExpectedOutcome -eq "pass") {
                    if (-not [bool]$soakPayload.passed) {
                        $errors.Add("underlying soak evidence is not passing")
                    }
                    if ($failedGates.Count -gt 0) {
                        $errors.Add("underlying soak contains failed gates: $($failedGates -join ', ')")
                    }
                }
                else {
                    if ([bool]$soakPayload.passed) {
                        $errors.Add("underlying soak evidence is not failing")
                    }
                    if ($failedGates.Count -eq 0) {
                        $errors.Add("failing soak receipt has no failed runner gate")
                    }
                }
            }
            catch {
                $errors.Add("underlying soak evidence JSON is invalid")
            }
        }
    }

    return [pscustomobject]@{
        complete = $true
        valid = $errors.Count -eq 0
        path = $Path
        sha256 = (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant()
        errors = @($errors)
        evidence = @($evidenceStatuses)
    }
}

function Get-PilotRuntimeStageOutcome {
    param(
        [Parameter(Mandatory = $true)][string]$Name,
        [Parameter(Mandatory = $true)]$PassStatus,
        [Parameter(Mandatory = $true)]$FailureStatus
    )
    $errors = [System.Collections.Generic.List[string]]::new()
    if ([bool]$PassStatus.complete -and -not [bool]$PassStatus.valid) {
        $errors.Add("$Name has an existing frozen success receipt whose receipt/evidence verification failed")
    }
    if ([bool]$FailureStatus.complete -and -not [bool]$FailureStatus.valid) {
        $errors.Add("${Name}_failure has an existing frozen failure receipt whose receipt/evidence verification failed")
    }
    if ([bool]$PassStatus.complete -and [bool]$FailureStatus.complete) {
        $errors.Add("$Name has both pass and fail receipts")
    }
    return [pscustomobject]@{
        name = $Name
        passed = [bool]$PassStatus.valid
        terminal_failure = [bool]$FailureStatus.valid
        evidence_integrity_healthy = $errors.Count -eq 0
        evidence_integrity_errors = @($errors)
    }
}
