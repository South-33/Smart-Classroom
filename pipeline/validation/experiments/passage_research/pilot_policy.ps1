function Get-PilotActiveProspectivePolicy {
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
        pointer_path = $pointerPath
        path = $policyPath
        sha256 = $actualSha
    }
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
            schema_version = 1
            purpose = "mutable control-plane pointer to the currently active frozen prospective passage-audit policy"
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
