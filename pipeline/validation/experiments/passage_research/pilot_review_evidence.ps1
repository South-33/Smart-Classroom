function Test-PilotReviewArtifact {
    param(
        [Parameter(Mandatory = $true)][string]$RepoRoot,
        [string]$Path,
        [string]$Sha256,
        [string]$AllowedRoot = ""
    )
    if ([string]::IsNullOrWhiteSpace($Path) -or [string]::IsNullOrWhiteSpace($Sha256)) {
        return [pscustomobject]@{
            valid = $false
            path = $Path
            expected_sha256 = $Sha256
            actual_sha256 = $null
            error = "review artifact reference is incomplete"
        }
    }
    $resolved = if ([System.IO.Path]::IsPathRooted($Path)) {
        [System.IO.Path]::GetFullPath($Path)
    }
    else {
        [System.IO.Path]::GetFullPath((Join-Path $RepoRoot ($Path.Replace("/", "\"))))
    }
    if ($AllowedRoot) {
        $allowedFull = [System.IO.Path]::GetFullPath($AllowedRoot).TrimEnd('\', '/')
        $allowedPrefix = $allowedFull + [System.IO.Path]::DirectorySeparatorChar
        if (
            -not $resolved.Equals($allowedFull, [System.StringComparison]::OrdinalIgnoreCase) -and
            -not $resolved.StartsWith($allowedPrefix, [System.StringComparison]::OrdinalIgnoreCase)
        ) {
            return [pscustomobject]@{
                valid = $false
                path = $resolved
                expected_sha256 = $Sha256.ToLowerInvariant()
                actual_sha256 = $null
                error = "review artifact is outside the allowed review root"
            }
        }
    }
    if (-not (Test-Path -LiteralPath $resolved -PathType Leaf)) {
        return [pscustomobject]@{
            valid = $false
            path = $resolved
            expected_sha256 = $Sha256.ToLowerInvariant()
            actual_sha256 = $null
            error = "review artifact is missing"
        }
    }
    $actual = (Get-FileHash -LiteralPath $resolved -Algorithm SHA256).Hash.ToLowerInvariant()
    $expected = $Sha256.ToLowerInvariant()
    return [pscustomobject]@{
        valid = [bool]($actual -eq $expected)
        path = $resolved
        expected_sha256 = $expected
        actual_sha256 = $actual
        error = if ($actual -eq $expected) { $null } else { "review artifact SHA does not match its hash-bound index" }
    }
}

function Assert-PilotReviewArtifact {
    param(
        [Parameter(Mandatory = $true)][string]$RepoRoot,
        [Parameter(Mandatory = $true)][string]$Path,
        [Parameter(Mandatory = $true)][string]$Sha256,
        [string]$AllowedRoot = "",
        [string]$Context = "review artifact"
    )
    $status = Test-PilotReviewArtifact -RepoRoot $RepoRoot -Path $Path -Sha256 $Sha256 -AllowedRoot $AllowedRoot
    if (-not [bool]$status.valid) {
        throw "$Context integrity failure: $([string]$status.error): $([string]$status.path). Do not inspect or freeze truth from this derived artifact."
    }
    return $status
}

function Get-PilotCanonicalReviewUnits {
    param(
        [Parameter(Mandatory = $true)][object[]]$Segments
    )
    $canonicalUnits = @()
    foreach ($segment in $Segments) {
        $segmentId = [string]$segment.segment_id
        $units = if ($null -ne $segment.review_units -and @($segment.review_units).Count -gt 0) {
            @($segment.review_units)
        }
        else {
            @($segment.pages)
        }
        $pageNumber = 0
        foreach ($unit in $units) {
            $pageNumber += 1
            $canonical = $unit | Select-Object *
            if (-not [string]$canonical.segment_id -and $segmentId) {
                $canonical | Add-Member -NotePropertyName segment_id -NotePropertyValue $segmentId -Force
            }
            if ($null -eq $canonical.page_number) {
                $canonical | Add-Member -NotePropertyName page_number -NotePropertyValue $pageNumber -Force
            }
            if (-not [string]$canonical.page_id -and [string]$canonical.segment_id) {
                $canonical | Add-Member -NotePropertyName page_id -NotePropertyValue ("{0}:page_{1:D3}" -f [string]$canonical.segment_id, [int]$canonical.page_number) -Force
            }
            $canonicalUnits += $canonical
        }
    }
    return @($canonicalUnits)
}

function Resolve-PilotReviewProgressUnit {
    param(
        [Parameter(Mandatory = $true)][object[]]$IndexReviewUnits,
        [AllowNull()]$ProgressNextUnit,
        [string]$Context = "prospective review progress"
    )
    if ($null -eq $ProgressNextUnit) { return $null }

    $progressPageId = [string]$ProgressNextUnit.page_id
    $progressSegmentId = [string]$ProgressNextUnit.segment_id
    $progressPageNumber = if ($null -ne $ProgressNextUnit.page_number) { [int]$ProgressNextUnit.page_number } else { 0 }
    $progressPath = [string]$ProgressNextUnit.path
    $progressSha = ([string]$ProgressNextUnit.sha256).ToLowerInvariant()
    $canonical = $null

    if ($progressPageId) {
        $canonical = @(
            $IndexReviewUnits | Where-Object {
                [string]$_.page_id -and [string]$_.page_id -eq $progressPageId
            } | Select-Object -First 1
        ) | Select-Object -First 1
        if ($null -ne $canonical) {
            if ($progressPath -and [string]$canonical.path -ne $progressPath) {
                throw "$Context conflicts with the hash-bound review index path for page_id=$progressPageId"
            }
            if ($progressSha -and ([string]$canonical.sha256).ToLowerInvariant() -ne $progressSha) {
                throw "$Context conflicts with the hash-bound review index SHA for page_id=$progressPageId"
            }
        }
    }

    if ($null -eq $canonical -and $progressPath -and $progressSha) {
        $canonical = @(
            $IndexReviewUnits | Where-Object {
                [string]$_.path -eq $progressPath -and
                ([string]$_.sha256).ToLowerInvariant() -eq $progressSha
            } | Select-Object -First 1
        ) | Select-Object -First 1
    }

    if (
        $null -eq $canonical -and
        $progressSegmentId -and
        $progressPageNumber -gt 0 -and
        $progressSha
    ) {
        $legacyMatches = @(
            $IndexReviewUnits | Where-Object {
                [string]$_.segment_id -eq $progressSegmentId -and
                [int]$_.page_number -eq $progressPageNumber -and
                ([string]$_.sha256).ToLowerInvariant() -eq $progressSha
            }
        )
        if ($legacyMatches.Count -gt 1) {
            throw "$Context is ambiguous in the hash-bound review index for segment=$progressSegmentId page=$progressPageNumber"
        }
        if ($legacyMatches.Count -eq 1) {
            $canonical = $legacyMatches[0]
        }
    }

    if ($null -eq $canonical) {
        throw "$Context points at a review unit that is not present in the hash-bound review index"
    }

    $identityChecks = @(
        @{ name = "segment_id"; progress = $ProgressNextUnit.PSObject.Properties["segment_id"]; canonical = $canonical.PSObject.Properties["segment_id"]; type = "string" },
        @{ name = "page_number"; progress = $ProgressNextUnit.PSObject.Properties["page_number"]; canonical = $canonical.PSObject.Properties["page_number"]; type = "int" },
        @{ name = "first_frame"; progress = $ProgressNextUnit.PSObject.Properties["first_frame"]; canonical = $canonical.PSObject.Properties["first_frame"]; type = "int" },
        @{ name = "last_frame"; progress = $ProgressNextUnit.PSObject.Properties["last_frame"]; canonical = $canonical.PSObject.Properties["last_frame"]; type = "int" }
    )
    foreach ($check in $identityChecks) {
        if ($null -eq $check.progress -or $null -eq $check.canonical) { continue }
        $matches = if ($check.type -eq "int") {
            [int]$check.progress.Value -eq [int]$check.canonical.Value
        }
        else {
            [string]$check.progress.Value -eq [string]$check.canonical.Value
        }
        if (-not $matches) {
            throw "$Context conflicts with the hash-bound review index $($check.name) for page_id=$progressPageId"
        }
    }

    $resolved = $canonical | Select-Object *
    if (-not [string]$resolved.page_id -and $progressPageId) {
        $resolved | Add-Member -NotePropertyName page_id -NotePropertyValue $progressPageId -Force
    }
    return $resolved
}

