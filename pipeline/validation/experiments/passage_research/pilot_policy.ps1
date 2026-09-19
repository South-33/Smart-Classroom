function Get-PilotProspectivePolicyState {
    param([Parameter(Mandatory = $true)][string]$RepoRoot)

    $pointerPath = Join-Path $RepoRoot "pipeline\validation\experiments\passage_research\pilot_active_prospective_policy.json"
    if (-not (Test-Path -LiteralPath $pointerPath -PathType Leaf)) {
        throw "Active prospective policy pointer is missing: $pointerPath"
    }
    try {
        $pointer = Get-Content -LiteralPath $pointerPath -Raw -Encoding UTF8 | ConvertFrom-Json
    }
    catch {
        throw "Active prospective policy pointer is invalid JSON: $($_.Exception.Message)"
    }

    $state = if ($null -ne $pointer.PSObject.Properties["state"]) {
        ([string]$pointer.state).Trim().ToLowerInvariant()
    }
    else {
        "active"
    }
    if ($state -eq "inactive") {
        $closureRelative = ([string]$pointer.retirement_closure_path).Trim()
        $reason = ([string]$pointer.reason).Trim()
        if (-not $closureRelative -or -not $reason) {
            throw "Inactive prospective policy pointer is incomplete: $pointerPath"
        }
        $closurePath = if ([System.IO.Path]::IsPathRooted($closureRelative)) {
            [System.IO.Path]::GetFullPath($closureRelative)
        }
        else {
            [System.IO.Path]::GetFullPath((Join-Path $RepoRoot $closureRelative))
        }
        if (-not (Test-Path -LiteralPath $closurePath -PathType Leaf)) {
            throw "Inactive prospective policy retirement closure is missing: $closurePath"
        }
        try {
            $closure = Get-Content -LiteralPath $closurePath -Raw -Encoding UTF8 | ConvertFrom-Json
        }
        catch {
            throw "Inactive prospective policy retirement closure is invalid JSON: $($_.Exception.Message)"
        }
        if (
            [bool]$closure.collection_after_boundary.validation_audits_enabled -or
            -not [bool]$closure.collection_after_boundary.resume_requires_new_prospective_policy
        ) {
            throw "Inactive prospective policy pointer does not reference a fail-closed retirement closure: $closurePath"
        }
        $retiredPolicyPath = [string]$closure.prospective_policy.path
        $retiredPolicySha = ([string]$closure.prospective_policy.sha256).ToLowerInvariant()
        if (-not $retiredPolicyPath -or $retiredPolicySha -notmatch '^[0-9a-f]{64}$') {
            throw "Inactive prospective policy retirement closure is missing the retired policy binding: $closurePath"
        }
        return [pscustomobject]@{
            active = $false
            state = "inactive"
            reason = $reason
            pointer_path = $pointerPath
            retirement_closure_path = $closurePath
            retired_policy_path = $retiredPolicyPath
            retired_policy_sha256 = $retiredPolicySha
        }
    }
    if ($state -ne "active") {
        throw "Active prospective policy pointer has unsupported state '$state': $pointerPath"
    }

    $relativePolicy = [string]$pointer.policy_path
    $expectedSha = ([string]$pointer.sha256).ToLowerInvariant()
    if (-not $relativePolicy -or $expectedSha -notmatch '^[0-9a-f]{64}$') {
        throw "Active prospective policy pointer is incomplete: $pointerPath"
    }
    $policyPath = if ([System.IO.Path]::IsPathRooted($relativePolicy)) {
        [System.IO.Path]::GetFullPath($relativePolicy)
    }
    else {
        [System.IO.Path]::GetFullPath((Join-Path $RepoRoot $relativePolicy))
    }
    if (-not (Test-Path -LiteralPath $policyPath -PathType Leaf)) {
        throw "Active frozen prospective policy is missing: $policyPath"
    }
    $actualSha = (Get-FileHash -LiteralPath $policyPath -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($actualSha -ne $expectedSha) {
        throw "Active frozen prospective policy hash mismatch: expected $expectedSha, got $actualSha ($policyPath)"
    }
    return [pscustomobject]@{
        active = $true
        state = "active"
        reason = $null
        pointer_path = $pointerPath
        path = $policyPath
        sha256 = $actualSha
    }
}

function Get-PilotActiveProspectivePolicy {
    param([Parameter(Mandatory = $true)][string]$RepoRoot)

    $state = Get-PilotProspectivePolicyState -RepoRoot $RepoRoot
    if (-not [bool]$state.active) {
        throw "No active prospective passage-audit policy. Collection is paused until a new frozen successor policy is activated. Reason: $($state.reason)"
    }
    return $state
}

function Set-PilotActiveProspectivePolicy {
    param(
        [Parameter(Mandatory = $true)][string]$RepoRoot,
        [Parameter(Mandatory = $true)][string]$PolicyPath
    )
    $root = (Resolve-Path -LiteralPath $RepoRoot).Path.TrimEnd('\')
    $resolved = (Resolve-Path -LiteralPath $PolicyPath).Path
    $prefix = $root + '\'
    if (-not $resolved.StartsWith($prefix, [System.StringComparison]::OrdinalIgnoreCase)) {
        throw "Prospective policy must live inside the repository: $resolved"
    }
    $relative = $resolved.Substring($prefix.Length).Replace('\', '/')
    $sha = (Get-FileHash -LiteralPath $resolved -Algorithm SHA256).Hash.ToLowerInvariant()
    $pointerPath = Join-Path $root "pipeline\validation\experiments\passage_research\pilot_active_prospective_policy.json"
    $temporary = "$pointerPath.tmp-$PID-$([guid]::NewGuid().ToString('N'))"
    try {
        [pscustomobject]@{
            schema_version = 2
            purpose = "mutable control-plane pointer to the currently active frozen prospective passage-audit policy"
            state = "active"
            policy_path = $relative
            sha256 = $sha
        } | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath $temporary -Encoding UTF8
        Move-Item -LiteralPath $temporary -Destination $pointerPath -Force
    }
    finally {
        Remove-Item -LiteralPath $temporary -Force -ErrorAction SilentlyContinue
    }
    return Get-PilotActiveProspectivePolicy -RepoRoot $root
}

function Set-PilotNoActiveProspectivePolicy {
    param(
        [Parameter(Mandatory = $true)][string]$RepoRoot,
        [Parameter(Mandatory = $true)][string]$RetirementClosurePath,
        [Parameter(Mandatory = $true)][string]$Reason
    )

    $root = (Resolve-Path -LiteralPath $RepoRoot).Path.TrimEnd('\')
    $resolvedClosure = (Resolve-Path -LiteralPath $RetirementClosurePath).Path
    $prefix = $root + '\'
    if (-not $resolvedClosure.StartsWith($prefix, [System.StringComparison]::OrdinalIgnoreCase)) {
        throw "Retirement closure must live inside the repository: $resolvedClosure"
    }
    $closure = Get-Content -LiteralPath $resolvedClosure -Raw -Encoding UTF8 | ConvertFrom-Json
    if (
        [bool]$closure.collection_after_boundary.validation_audits_enabled -or
        -not [bool]$closure.collection_after_boundary.resume_requires_new_prospective_policy
    ) {
        throw "Retirement closure does not require a new prospective policy before collection resumes: $resolvedClosure"
    }
    $relativeClosure = $resolvedClosure.Substring($prefix.Length).Replace('\', '/')
    $pointerPath = Join-Path $root "pipeline\validation\experiments\passage_research\pilot_active_prospective_policy.json"
    $temporary = "$pointerPath.tmp-$PID-$([guid]::NewGuid().ToString('N'))"
    try {
        [pscustomobject]@{
            schema_version = 2
            purpose = "mutable control-plane state for prospective passage-audit collection"
            state = "inactive"
            reason = $Reason
            retirement_closure_path = $relativeClosure
        } | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath $temporary -Encoding UTF8
        Move-Item -LiteralPath $temporary -Destination $pointerPath -Force
    }
    finally {
        Remove-Item -LiteralPath $temporary -Force -ErrorAction SilentlyContinue
    }
    return Get-PilotProspectivePolicyState -RepoRoot $root
}
