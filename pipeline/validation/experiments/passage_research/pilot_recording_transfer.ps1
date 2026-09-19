<#
.SYNOPSIS
Boundary-aware transfer helper for pilot automatic-recorder validation.

.DESCRIPTION
`inbox` performs candidate-blind safe-file inventory on the Jetson. It lists
validation-audit marker plus pre-truth-safe media/timing file names and byte
sizes, then groups completed recorder sessions starting within one minute as
fragments of one scheduled audit occurrence. It does not open or transfer file
contents, manifests, samples, trigger metadata, or model output.

`policy-status` reads only the recorder's public status, persisted independent
audit schedule, and system clock-synchronization metadata, then compares the
recorder contract against a frozen prospective policy. It does not inspect
recordings or candidate output.

`runtime-status` invokes the Jetson's privacy-safe passage runtime-boundary
reader. It returns only deployed candidate/model identifiers, inference
schedule settings, camera throughput, and nonsemantic detector-signal scalars.
When talking to an older deployed reader that predates the anonymous pilot's
`model_sha256` field, the client fetches only that one scalar from status.json
and adds it to the safe boundary. It never transfers the containing status
document.
It does not expose tracks, identities, occupancy, events, or trigger reasons.

`opportunities` invokes the Jetson's privacy-safe validation-audit opportunity
reader. It returns only independent-scheduler counters, pre-outcome Camera A
signal scalars, and the passage runtime binding attached at each deadline.

`recording-inbox` lists ordinary automatic-recorder sessions carrying the
zero-content generic completion sentinel. It uses marker names and byte sizes
only and does not open media or candidate output.

`blind` copies only generic pre-truth-safe files for one completed automatic
recording: paired video, timing, and the empty generic completion sentinel.

`audit` copies only pre-truth-safe files: paired video, timing, the empty
validation-audit marker, and an empty completion sentinel written only after the
writer closes. The completion sentinel is required, so an in-progress audit
fails closed without relying on timing or repeated media copies.

`media` restores or verifies only the files already bound by a frozen selection.
This is the recovery path for pre-deployment audits that predate the completion
sentinel. Every restored byte must match the frozen selection exactly, and local
candidate-output files are forbidden.

`live` is the explicit post-truth boundary crossing. It first ensures that the
frozen selection media for reviewed sessions are still present and hash-exact,
restoring missing files from the Jetson only when they match the frozen hashes.
It then copies manifest.json, validates its declared sample sidecar, and copies
that exact sidecar after verifying that frozen truth is bound to the exact
selection and asserts truth-before-live-output review.

No mode silently replaces an existing file with different bytes.
#>
param(
    [Parameter(Mandatory = $true, Position = 0)]
    [ValidateSet("inbox", "policy-status", "runtime-status", "opportunities", "recording-inbox", "blind", "audit", "media", "live")]
    [string]$Mode,

    [Alias("session-id")]
    [string]$SessionId = "",

    [string]$Selection = "",

    [string]$Truth = "",

    [string]$Policy = "",

    [string]$Media = "output/automatic_recordings",

    [Alias("remote-recording-root")]
    [string]$RemoteRecordingRoot = "",

    [Alias("fragment-window-seconds")]
    [ValidateRange(1, 300)]
    [int]$FragmentWindowSeconds = 60
)

$ErrorActionPreference = "Stop"

$repoRoot = Resolve-Path (Join-Path $PSScriptRoot "..\..\..\..")
$genericCompleteMarker = "recording.complete"
$auditCompleteMarker = "validation_audit.complete"
$genericPreTruthFiles = @($genericCompleteMarker, "timing.jsonl", "camera_a.mp4", "camera_b.mp4")
$auditPreTruthFiles = @($auditCompleteMarker, "validation_audit.marker", "timing.jsonl", "camera_a.mp4", "camera_b.mp4")
$safePreTruthFiles = @($genericPreTruthFiles + $auditPreTruthFiles | Sort-Object -Unique)
$allowedSampleSidecars = @("samples.jsonl", "samples.jsonl.gz")
$candidateOutputFiles = @("manifest.json") + $allowedSampleSidecars

function Resolve-RepoPath {
    param([Parameter(Mandatory = $true)][string]$Path)
    if ([System.IO.Path]::IsPathRooted($Path)) {
        return [System.IO.Path]::GetFullPath($Path)
    }
    return [System.IO.Path]::GetFullPath((Join-Path $repoRoot $Path))
}

function Assert-SafeSessionId {
    param([Parameter(Mandatory = $true)][string]$Value)
    if ($Value -notmatch '^[A-Za-z0-9_.-]+$') {
        throw "Unsafe recording session ID: $Value"
    }
}

function Assert-SafeRemoteRecordingRoot {
    param([Parameter(Mandatory = $true)][string]$Value)
    if ($Value -notmatch '^/[A-Za-z0-9_./-]+$') {
        throw "Unsafe remote recording root: $Value"
    }
}

function Get-SessionStartFromId {
    param([Parameter(Mandatory = $true)][string]$Value)
    if ($Value -notmatch '^(\d{8})_(\d{6})_[A-Za-z0-9]+$') {
        return $null
    }
    return [datetime]::ParseExact(
        "$($Matches[1])$($Matches[2])",
        "yyyyMMddHHmmss",
        [System.Globalization.CultureInfo]::InvariantCulture,
        [System.Globalization.DateTimeStyles]::None
    )
}

function Get-RemoteAuditInbox {
    param(
        [Parameter(Mandatory = $true)][string]$RemoteRoot,
        [Parameter(Mandatory = $true)][int]$ClusterWindowSeconds
    )

    Assert-SafeRemoteRecordingRoot $RemoteRoot
    $remote = "$($JetsonDefaults.User)@$($JetsonDefaults.HostName)"
    $findCommand = "find '$RemoteRoot' -mindepth 2 -maxdepth 2 \( -name validation_audit.marker -o -name validation_audit.complete -o -name timing.jsonl -o -name camera_a.mp4 -o -name camera_b.mp4 \) -printf '%h|%f|%s\n' | sort"
    $lines = @(
        & ssh @(
            "-i", $JetsonDefaults.KeyPath,
            "-o", "ConnectTimeout=7",
            "-o", "BatchMode=yes",
            "-o", "ServerAliveInterval=5",
            "-o", "ServerAliveCountMax=2",
            "-o", "StrictHostKeyChecking=accept-new",
            $remote,
            $findCommand
        )
    )
    if ($LASTEXITCODE -ne 0) {
        throw "Could not list validation-audit markers on the Jetson (exit $LASTEXITCODE)"
    }

    $bySession = @{}
    foreach ($line in $lines) {
        $parts = [string]$line -split '\|', 3
        if ($parts.Count -ne 3) {
            continue
        }
        $session = Split-Path $parts[0] -Leaf
        Assert-SafeSessionId $session
        if (-not $bySession.ContainsKey($session)) {
            $bySession[$session] = [ordered]@{
                session_id = $session
                started_at = Get-SessionStartFromId $session
                marker_bytes = $null
                completion_bytes = $null
                safe_file_bytes = [ordered]@{}
            }
        }
        $bytes = [int64]$parts[2]
        $bySession[$session].safe_file_bytes[$parts[1]] = $bytes
        if ($parts[1] -eq "validation_audit.marker") {
            $bySession[$session].marker_bytes = $bytes
        }
        elseif ($parts[1] -eq $auditCompleteMarker) {
            $bySession[$session].completion_bytes = $bytes
        }
    }

    $requiredMediaFiles = @("camera_a.mp4", "camera_b.mp4", "timing.jsonl")
    $sessions = @(
        $bySession.Values |
            Where-Object { $null -ne $_.marker_bytes -or $null -ne $_.completion_bytes } |
            ForEach-Object {
                $row = $_
                $started = $_.started_at
                $provenanceInvalid = ($null -eq $_.marker_bytes) -or ($_.marker_bytes -ne 0) -or (($null -ne $_.completion_bytes) -and ($_.completion_bytes -ne 0))
                $completedForDisposition = ($_.marker_bytes -eq 0 -and $_.completion_bytes -eq 0)
                $missingRequired = @(
                    $requiredMediaFiles | Where-Object {
                        -not $row.safe_file_bytes.Contains($_) -or [int64]$row.safe_file_bytes[$_] -le 0
                    }
                )
                [pscustomobject]@{
                    session_id = $_.session_id
                    started_at = if ($null -eq $started) { $null } else { $started.ToString("yyyy-MM-ddTHH:mm:ss") }
                    marker_zero_bytes = ($_.marker_bytes -eq 0)
                    completion_present = ($null -ne $_.completion_bytes)
                    completion_zero_bytes = ($_.completion_bytes -eq 0)
                    marker_only = ($_.marker_bytes -eq 0 -and $null -eq $_.completion_bytes)
                    provenance_invalid = $provenanceInvalid
                    completed_for_disposition = $completedForDisposition
                    complete_for_fetch = ($completedForDisposition -and $missingRequired.Count -eq 0)
                    acquisition_fault_candidate = ($completedForDisposition -and $missingRequired.Count -gt 0)
                    missing_required_safe_files = $missingRequired
                    safe_file_bytes = [pscustomobject]$row.safe_file_bytes
                    _started = $started
                }
            } |
            Sort-Object _started, session_id
    )

    $complete = @($sessions | Where-Object { $_.completed_for_disposition -and $null -ne $_._started })
    $occurrences = @()
    $cluster = @()
    $lastStart = $null
    foreach ($row in $complete) {
        if ($null -eq $lastStart -or ($row._started - $lastStart).TotalSeconds -le $ClusterWindowSeconds) {
            $cluster += $row
        }
        else {
            $occurrences += ,$cluster
            $cluster = @($row)
        }
        $lastStart = $row._started
    }
    if ($cluster.Count) {
        $occurrences += ,$cluster
    }

    $occurrenceRows = @(
        for ($i = 0; $i -lt $occurrences.Count; $i++) {
            $members = @($occurrences[$i])
            [pscustomobject]@{
                occurrence_index = $i + 1
                started_at = $members[0].started_at
                session_ids = @($members | ForEach-Object { $_.session_id })
                session_count = $members.Count
                fragmented = ($members.Count -gt 1)
                fragment_start_span_seconds = if ($members.Count -gt 1) {
                    [math]::Round(($members[-1]._started - $members[0]._started).TotalSeconds, 3)
                } else { 0.0 }
            }
        }
    )
    $publicSessions = @(
        $sessions | Select-Object session_id, started_at, marker_zero_bytes, completion_present, completion_zero_bytes, marker_only, provenance_invalid, completed_for_disposition, complete_for_fetch, acquisition_fault_candidate, missing_required_safe_files, safe_file_bytes
    )
    return [pscustomobject]@{
        mode = "inbox"
        input_contract = "remote directory names + pre-truth-safe validation marker/media/timing file names and byte sizes only; no file contents, manifest, samples, trigger metadata, or candidate output opened"
        remote_recording_root = $RemoteRoot
        fragment_window_seconds = $ClusterWindowSeconds
        summary = [pscustomobject]@{
            marked_session_count = $sessions.Count
            complete_session_count = $complete.Count
            fetch_ready_session_count = @($complete | Where-Object { $_.complete_for_fetch }).Count
            acquisition_fault_candidate_count = @($complete | Where-Object { $_.acquisition_fault_candidate }).Count
            complete_occurrence_count = $occurrenceRows.Count
            fragmented_occurrence_count = @($occurrenceRows | Where-Object { $_.fragmented }).Count
            marker_only_session_count = @($publicSessions | Where-Object { $_.marker_only }).Count
            invalid_provenance_session_count = @($publicSessions | Where-Object { $_.provenance_invalid }).Count
        }
        occurrences = $occurrenceRows
        sessions = $publicSessions
    }
}

function Get-RemoteRecordingInbox {
    param([Parameter(Mandatory = $true)][string]$RemoteRoot)

    Assert-SafeRemoteRecordingRoot $RemoteRoot
    $remote = "$($JetsonDefaults.User)@$($JetsonDefaults.HostName)"
    $findCommand = "find '$RemoteRoot' -mindepth 2 -maxdepth 2 \( -name recording.complete -o -name validation_audit.marker \) -printf '%h|%f|%s\n' | sort"
    $lines = @(
        & ssh @(
            "-i", $JetsonDefaults.KeyPath,
            "-o", "ConnectTimeout=7",
            "-o", "BatchMode=yes",
            "-o", "ServerAliveInterval=5",
            "-o", "ServerAliveCountMax=2",
            "-o", "StrictHostKeyChecking=accept-new",
            $remote,
            $findCommand
        )
    )
    if ($LASTEXITCODE -ne 0) {
        throw "Could not list generic recording completion markers on the Jetson (exit $LASTEXITCODE)"
    }

    $bySession = @{}
    foreach ($line in $lines) {
        $parts = [string]$line -split '\|', 3
        if ($parts.Count -ne 3) {
            continue
        }
        $session = Split-Path $parts[0] -Leaf
        Assert-SafeSessionId $session
        if (-not $bySession.ContainsKey($session)) {
            $bySession[$session] = [ordered]@{
                session_id = $session
                started_at = Get-SessionStartFromId $session
                completion_bytes = $null
                audit_marker_bytes = $null
            }
        }
        $bytes = [int64]$parts[2]
        if ($parts[1] -eq $genericCompleteMarker) {
            $bySession[$session].completion_bytes = $bytes
        }
        elseif ($parts[1] -eq "validation_audit.marker") {
            $bySession[$session].audit_marker_bytes = $bytes
        }
    }

    $sessions = @(
        $bySession.Values |
            Where-Object { $null -ne $_.completion_bytes } |
            ForEach-Object {
                [pscustomobject]@{
                    session_id = $_.session_id
                    started_at = if ($null -eq $_.started_at) { $null } else { $_.started_at.ToString("yyyy-MM-ddTHH:mm:ss") }
                    completion_zero_bytes = ($_.completion_bytes -eq 0)
                    validation_audit = ($_.audit_marker_bytes -eq 0)
                    provenance_invalid = ($_.completion_bytes -ne 0) -or (($null -ne $_.audit_marker_bytes) -and ($_.audit_marker_bytes -ne 0))
                    complete_for_fetch = ($_.completion_bytes -eq 0) -and (($null -eq $_.audit_marker_bytes) -or ($_.audit_marker_bytes -eq 0))
                    _started = $_.started_at
                }
            } |
            Sort-Object _started, session_id
    )
    $publicSessions = @(
        $sessions | Select-Object session_id, started_at, completion_zero_bytes, validation_audit, provenance_invalid, complete_for_fetch
    )
    return [pscustomobject]@{
        mode = "recording-inbox"
        input_contract = "remote directory names + recording.complete/validation_audit.marker existence and byte size only; no media or candidate output opened"
        remote_recording_root = $RemoteRoot
        summary = [pscustomobject]@{
            completed_session_count = @($publicSessions | Where-Object { $_.complete_for_fetch }).Count
            ordinary_completed_session_count = @($publicSessions | Where-Object { $_.complete_for_fetch -and -not $_.validation_audit }).Count
            audit_completed_session_count = @($publicSessions | Where-Object { $_.complete_for_fetch -and $_.validation_audit }).Count
            invalid_provenance_session_count = @($publicSessions | Where-Object { $_.provenance_invalid }).Count
        }
        sessions = $publicSessions
    }
}

function Get-RemoteAuditPolicyStatus {
    param([Parameter(Mandatory = $true)][string]$PolicyPath)

    $resolvedPolicy = Resolve-RepoPath $PolicyPath
    if (-not (Test-Path -LiteralPath $resolvedPolicy -PathType Leaf)) {
        throw "Frozen prospective policy does not exist: $resolvedPolicy"
    }
    $policyPayload = Get-Content -LiteralPath $resolvedPolicy -Raw -Encoding UTF8 | ConvertFrom-Json
    $expectedDuration = [double]$policyPayload.capture_contract.expected_duration_seconds
    $expectedInterval = [double]$policyPayload.collection_schedule.audit_interval_seconds
    $expectedJitter = [double]$policyPayload.collection_schedule.audit_jitter_seconds
    $expectedOutputWidth = 0
    $expectedOutputHeight = 0
    $requiresOutputGeometryBinding = ([int]$policyPayload.schema_version -ge 2)
    if ($null -ne $policyPayload.capture_contract.saved_video_size) {
        $savedSize = @($policyPayload.capture_contract.saved_video_size)
        if ($savedSize.Count -ne 2) {
            throw "Frozen prospective policy saved_video_size must contain exactly width,height: $resolvedPolicy"
        }
        $expectedOutputWidth = [int]$savedSize[0]
        $expectedOutputHeight = [int]$savedSize[1]
    }
    elseif ($requiresOutputGeometryBinding) {
        throw "Schema v2+ prospective policy must bind capture_contract.saved_video_size: $resolvedPolicy"
    }
    $expectedRequireInputUsable = $false
    if ($null -ne $policyPayload.collection_schedule.require_passage_input_usable) {
        $expectedRequireInputUsable = [bool]$policyPayload.collection_schedule.require_passage_input_usable
    }
    $expectedLocalUtcOffsetMinutes = 0
    if ($null -ne $policyPayload.collection_schedule.PSObject.Properties["local_utc_offset_minutes"]) {
        $expectedLocalUtcOffsetMinutes = [int]$policyPayload.collection_schedule.local_utc_offset_minutes
    }
    $expectedIsoWeekdays = @()
    if ($null -ne $policyPayload.collection_schedule.PSObject.Properties["iso_weekdays"] -and $null -ne $policyPayload.collection_schedule.iso_weekdays) {
        $expectedIsoWeekdays = @($policyPayload.collection_schedule.iso_weekdays | ForEach-Object { [int]$_ })
    }
    $expectedLocalTimeWindows = @()
    if ($null -ne $policyPayload.collection_schedule.PSObject.Properties["local_time_windows"] -and $null -ne $policyPayload.collection_schedule.local_time_windows) {
        $expectedLocalTimeWindows = @($policyPayload.collection_schedule.local_time_windows | ForEach-Object { [string]$_ })
    }
    if (
        $expectedDuration -le 0 -or
        $expectedInterval -le 0 -or
        $expectedJitter -lt 0 -or
        (($expectedOutputWidth -eq 0) -xor ($expectedOutputHeight -eq 0)) -or
        $expectedOutputWidth -lt 0 -or
        $expectedOutputHeight -lt 0
    ) {
        throw "Frozen prospective policy has an invalid recorder audit schedule contract: $resolvedPolicy"
    }

    $remote = "$($JetsonDefaults.User)@$($JetsonDefaults.HostName)"
    $sshArgs = @(
        "-i", $JetsonDefaults.KeyPath,
        "-o", "ConnectTimeout=7",
        "-o", "BatchMode=yes",
        "-o", "ServerAliveInterval=5",
        "-o", "ServerAliveCountMax=2",
        "-o", "StrictHostKeyChecking=accept-new",
        $remote
    )
    # One SSH handshake is materially faster than three on the normal agent
    # control loop. Keep the same candidate-blind inputs, but delimit them in a
    # single remote snapshot so status/schedule/clock are also closer in time.
    $remoteSnapshotCommand = @'
printf '%s\n' '__SMARTCAMPUS_STATUS_BEGIN__'
cat "$HOME/.local/state/smartcampus/recorder/status.json" || exit 21
printf '%s\n' '__SMARTCAMPUS_SCHEDULE_BEGIN__'
cat "$HOME/.local/state/smartcampus/recorder/validation_audit_schedule.json" || exit 22
printf '%s\n' '__SMARTCAMPUS_CLOCK_BEGIN__'
timedatectl show -p NTPSynchronized -p NTP -p Timezone -p LocalRTC 2>/dev/null || true
'@
    $snapshotText = @(& ssh @sshArgs $remoteSnapshotCommand) -join "`n"
    if ($LASTEXITCODE -ne 0 -or -not $snapshotText.Trim()) {
        throw "Could not read recorder policy snapshot on the Jetson."
    }
    $snapshotMatch = [regex]::Match(
        $snapshotText,
        '(?s)^__SMARTCAMPUS_STATUS_BEGIN__\r?\n(.*?)\r?\n__SMARTCAMPUS_SCHEDULE_BEGIN__\r?\n(.*?)\r?\n__SMARTCAMPUS_CLOCK_BEGIN__\r?\n?(.*)$'
    )
    if (-not $snapshotMatch.Success) {
        throw "Recorder policy snapshot was missing one or more expected sections."
    }
    $statusText = $snapshotMatch.Groups[1].Value.Trim()
    $scheduleText = $snapshotMatch.Groups[2].Value.Trim()
    if (-not $statusText -or -not $scheduleText) {
        throw "Recorder policy snapshot returned empty status or schedule JSON."
    }
    $clockLines = @($snapshotMatch.Groups[3].Value -split "`r?`n" | Where-Object { $_ })
    $clockExitCode = 0
    $clockMetadata = @{}
    if ($clockExitCode -eq 0) {
        foreach ($line in $clockLines) {
            $parts = @(([string]$line).Split('=', 2))
            if ($parts.Count -eq 2) { $clockMetadata[$parts[0]] = $parts[1] }
        }
    }
    try {
        $status = $statusText | ConvertFrom-Json
        $schedule = $scheduleText | ConvertFrom-Json
    }
    catch {
        throw "Recorder policy state returned invalid JSON: $($_.Exception.Message)"
    }
    $inputQualificationSupported = (
        $null -ne $status.PSObject.Properties["validation_audit_require_passage_input_usable"] -and
        $null -ne $status.PSObject.Properties["validation_audit_opportunity_count"] -and
        $null -ne $schedule.PSObject.Properties["opportunity_count"]
    )

    $mismatches = [System.Collections.Generic.List[string]]::new()
    $actualDuration = [double]$status.validation_audit_duration_seconds
    $actualInterval = [double]$status.validation_audit_interval_seconds
    $actualJitter = [double]$status.validation_audit_jitter_seconds
    $actualRequireInputUsable = [bool]$status.validation_audit_require_passage_input_usable
    $actualLocalUtcOffsetMinutes = 0
    if ($null -ne $status.PSObject.Properties["validation_audit_local_utc_offset_minutes"]) {
        $actualLocalUtcOffsetMinutes = [int]$status.validation_audit_local_utc_offset_minutes
    }
    $actualIsoWeekdays = @()
    if ($null -ne $status.PSObject.Properties["validation_audit_weekdays"] -and $null -ne $status.validation_audit_weekdays) {
        $actualIsoWeekdays = @($status.validation_audit_weekdays | ForEach-Object { [int]$_ })
    }
    $actualLocalTimeWindows = @()
    if ($null -ne $status.PSObject.Properties["validation_audit_local_windows"] -and $null -ne $status.validation_audit_local_windows) {
        $actualLocalTimeWindows = @($status.validation_audit_local_windows | ForEach-Object { [string]$_ })
    }
    $actualOutputWidth = 0
    $actualOutputHeight = 0
    if ($null -ne $status.PSObject.Properties["validation_audit_output_size"] -and $null -ne $status.validation_audit_output_size) {
        $actualSavedSize = @($status.validation_audit_output_size)
        if ($actualSavedSize.Count -eq 2) {
            $actualOutputWidth = [int]$actualSavedSize[0]
            $actualOutputHeight = [int]$actualSavedSize[1]
        }
    }
    if ([math]::Abs($actualDuration - $expectedDuration) -gt 0.000001) {
        $mismatches.Add("duration_seconds live=$actualDuration expected=$expectedDuration")
    }
    if ([math]::Abs($actualInterval - $expectedInterval) -gt 0.000001) {
        $mismatches.Add("interval_seconds live=$actualInterval expected=$expectedInterval")
    }
    if ([math]::Abs($actualJitter - $expectedJitter) -gt 0.000001) {
        $mismatches.Add("jitter_seconds live=$actualJitter expected=$expectedJitter")
    }
    if ($actualRequireInputUsable -ne $expectedRequireInputUsable) {
        $mismatches.Add("require_passage_input_usable live=$actualRequireInputUsable expected=$expectedRequireInputUsable")
    }
    if ($actualLocalUtcOffsetMinutes -ne $expectedLocalUtcOffsetMinutes) {
        $mismatches.Add("local_utc_offset_minutes live=$actualLocalUtcOffsetMinutes expected=$expectedLocalUtcOffsetMinutes")
    }
    $expectedIsoWeekdaysText = @($expectedIsoWeekdays) -join ','
    $actualIsoWeekdaysText = @($actualIsoWeekdays) -join ','
    if ($actualIsoWeekdaysText -cne $expectedIsoWeekdaysText) {
        $mismatches.Add("iso_weekdays live=$actualIsoWeekdaysText expected=$expectedIsoWeekdaysText")
    }
    $expectedLocalTimeWindowsText = @($expectedLocalTimeWindows) -join ','
    $actualLocalTimeWindowsText = @($actualLocalTimeWindows) -join ','
    if ($actualLocalTimeWindowsText -cne $expectedLocalTimeWindowsText) {
        $mismatches.Add("local_time_windows live=$actualLocalTimeWindowsText expected=$expectedLocalTimeWindowsText")
    }
    if ($expectedOutputWidth -gt 0 -or $expectedOutputHeight -gt 0) {
        if ($actualOutputWidth -ne $expectedOutputWidth -or $actualOutputHeight -ne $expectedOutputHeight) {
            $mismatches.Add("saved_video_size live=${actualOutputWidth}x${actualOutputHeight} expected=${expectedOutputWidth}x${expectedOutputHeight}")
        }
    }
    if (-not [bool]$status.validation_audit_schedule_persisted) {
        $mismatches.Add("validation_audit_schedule_persisted=false")
    }
    $recorderMode = [string]$status.mode
    if (-not $recorderMode -or $recorderMode -in @("starting", "stopped")) {
        $mismatches.Add("recorder_mode=$recorderMode")
    }
    if ([string]$status.validation_audit_schedule_boot_id -ne [string]$schedule.boot_id) {
        $mismatches.Add("schedule_boot_id differs between recorder status and persisted schedule")
    }
    if ([int]$status.validation_audit_missed_count -ne [int]$schedule.missed_count) {
        $mismatches.Add("missed_count differs between recorder status and persisted schedule")
    }
    if ([int]$status.validation_audit_schedule_reset_count -ne [int]$schedule.reset_count) {
        $mismatches.Add("reset_count differs between recorder status and persisted schedule")
    }
    if ([int]$status.validation_audit_opportunity_count -ne [int]$schedule.opportunity_count) {
        $mismatches.Add("opportunity_count differs between recorder status and persisted schedule")
    }
    if ([int]$status.validation_audit_input_usable_count -ne [int]$schedule.input_usable_count) {
        $mismatches.Add("input_usable_count differs between recorder status and persisted schedule")
    }
    if ([int]$status.validation_audit_input_unavailable_count -ne [int]$schedule.input_unavailable_count) {
        $mismatches.Add("input_unavailable_count differs between recorder status and persisted schedule")
    }
    if ([int]$status.validation_audit_input_unknown_count -ne [int]$schedule.input_unknown_count) {
        $mismatches.Add("input_unknown_count differs between recorder status and persisted schedule")
    }
    if ([int]$status.validation_audit_operational_missed_count -ne [int]$schedule.operational_missed_count) {
        $mismatches.Add("operational_missed_count differs between recorder status and persisted schedule")
    }
    if ([double]$schedule.next_monotonic_seconds -le 0) {
        $mismatches.Add("persisted next_monotonic_seconds is not positive")
    }

    $retention = if (
        $null -ne $status.PSObject.Properties["retention"] -and
        $null -ne $status.retention
    ) { $status.retention } else { $null }
    $retentionBytes = if ($null -ne $retention -and $null -ne $retention.PSObject.Properties["bytes"]) { $retention.bytes } else { $null }
    $retentionCounts = if ($null -ne $retention -and $null -ne $retention.PSObject.Properties["counts"]) { $retention.counts } else { $null }

    return [pscustomobject]@{
        mode = "policy-status"
        input_contract = "remote recorder status.json + validation_audit_schedule.json + timedatectl synchronization metadata only; no recording media, manifest, samples, activity, or candidate output opened"
        policy = [pscustomobject]@{
            path = $resolvedPolicy
            sha256 = (Get-FileHash -LiteralPath $resolvedPolicy -Algorithm SHA256).Hash.ToLowerInvariant()
            expected_duration_seconds = $expectedDuration
            expected_interval_seconds = $expectedInterval
            expected_jitter_seconds = $expectedJitter
            expected_require_passage_input_usable = $expectedRequireInputUsable
            expected_local_utc_offset_minutes = $expectedLocalUtcOffsetMinutes
            expected_iso_weekdays = @($expectedIsoWeekdays)
            expected_local_time_windows = @($expectedLocalTimeWindows)
            expected_output_width = $expectedOutputWidth
            expected_output_height = $expectedOutputHeight
        }
        conformant = ($mismatches.Count -eq 0)
        mismatches = @($mismatches)
        live = [pscustomobject]@{
            observed_at_utc = [string]$status.updated_at
            recorder_mode = $recorderMode
            clock = [pscustomobject]@{
                metadata_available = ($clockExitCode -eq 0 -and $clockMetadata.Count -gt 0)
                ntp_enabled = ($clockMetadata["NTP"] -eq "yes")
                ntp_synchronized = ($clockMetadata["NTPSynchronized"] -eq "yes")
                timezone = [string]$clockMetadata["Timezone"]
                local_rtc = ($clockMetadata["LocalRTC"] -eq "yes")
            }
            health_allowed = [bool]$status.health_allowed
            health_reasons = @($status.health_reasons)
            input_qualification_supported = $inputQualificationSupported
            validation_audit_active = [bool]$status.validation_audit_active
            duration_seconds = $actualDuration
            interval_seconds = $actualInterval
            jitter_seconds = $actualJitter
            require_passage_input_usable = $actualRequireInputUsable
            local_utc_offset_minutes = $actualLocalUtcOffsetMinutes
            iso_weekdays = @($actualIsoWeekdays)
            local_time_windows = @($actualLocalTimeWindows)
            current_time_in_scope = if ($null -ne $status.PSObject.Properties["validation_audit_current_time_in_scope"]) { [bool]$status.validation_audit_current_time_in_scope } else { $true }
            output_width = $actualOutputWidth
            output_height = $actualOutputHeight
            next_validation_audit_seconds = $status.next_validation_audit_seconds
            missed_count = [int]$status.validation_audit_missed_count
            reset_count = [int]$status.validation_audit_schedule_reset_count
            opportunity_count = [int]$status.validation_audit_opportunity_count
            input_usable_count = [int]$status.validation_audit_input_usable_count
            input_unavailable_count = [int]$status.validation_audit_input_unavailable_count
            input_unknown_count = [int]$status.validation_audit_input_unknown_count
            operational_missed_count = [int]$status.validation_audit_operational_missed_count
            schedule_persisted = [bool]$status.validation_audit_schedule_persisted
            writer_drops = [int]$status.writer_drops
            last_error = $status.last_error
            retention = [pscustomobject]@{
                running = [bool]$status.retention_running
                run_count = [int]$status.retention_run_count
                last_completed_at_utc = [string]$status.retention_last_completed_at
                disk_free_bytes = if ($null -ne $retention) { [int64]$retention.disk_free_bytes } else { $null }
                disk_total_bytes = if ($null -ne $retention) { [int64]$retention.disk_total_bytes } else { $null }
                class_bytes = $retentionBytes
                class_counts = $retentionCounts
            }
        }
        persisted_schedule = [pscustomobject]@{
            boot_id = [string]$schedule.boot_id
            next_monotonic_seconds = [double]$schedule.next_monotonic_seconds
            missed_count = [int]$schedule.missed_count
            reset_count = [int]$schedule.reset_count
            opportunity_count = [int]$schedule.opportunity_count
            input_usable_count = [int]$schedule.input_usable_count
            input_unavailable_count = [int]$schedule.input_unavailable_count
            input_unknown_count = [int]$schedule.input_unknown_count
            operational_missed_count = [int]$schedule.operational_missed_count
        }
    }
}

function Get-RemotePassageRuntimeStatus {
    $remote = "$($JetsonDefaults.User)@$($JetsonDefaults.HostName)"
    $sshArgs = @(
        "-i", $JetsonDefaults.KeyPath,
        "-o", "ConnectTimeout=7",
        "-o", "BatchMode=yes",
        "-o", "ServerAliveInterval=5",
        "-o", "ServerAliveCountMax=2",
        "-o", "StrictHostKeyChecking=accept-new",
        $remote
    )
    $repoRoot = $JetsonDefaults.RemotePath.TrimEnd("/")
    $remoteCommand = "cd '$repoRoot' && .venv/bin/python jetson/services/read_passage_runtime_boundary.py"
    $runtimeText = @(& ssh @sshArgs $remoteCommand) -join "`n"
    if ($LASTEXITCODE -ne 0 -or -not $runtimeText.Trim()) {
        throw "Could not read the privacy-safe passage runtime boundary on the Jetson."
    }
    try {
        $runtime = $runtimeText | ConvertFrom-Json
    }
    catch {
        throw "Passage runtime boundary returned invalid JSON: $($_.Exception.Message)"
    }
    if ([string]$runtime.record_type -ne "passage_runtime_boundary") {
        throw "Passage runtime boundary returned an unexpected record type."
    }

    # The Sep-18 anonymous pilot added model_sha256 to the safe boundary. Keep
    # this local client compatible with an older deployed helper without an
    # ad-hoc Jetson sync that would invalidate the production source receipt.
    # This command prints one scalar only; semantic status content never crosses
    # the candidate-blind boundary.
    if (-not [string]$runtime.passage.model_sha256) {
        $modelShaPython = @'
import json

with open("/dev/shm/smartcampus/status.json", encoding="utf-8") as handle:
    payload = json.load(handle)
print(str((payload.get("passage") or {}).get("model_sha256") or ""))
'@
        $modelShaBase64 = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($modelShaPython))
        $modelShaCommand = "echo $modelShaBase64 | base64 -d | python3 -"
        $modelSha = (@(& ssh @sshArgs $modelShaCommand) -join "`n").Trim().ToLowerInvariant()
        if ($LASTEXITCODE -ne 0) {
            throw "Could not read the privacy-safe Passage model SHA on the Jetson."
        }
        if ($modelSha -and $modelSha -notmatch '^[0-9a-f]{64}$') {
            throw "Jetson returned an invalid Passage model SHA."
        }
        if ($null -eq $runtime.passage.PSObject.Properties["model_sha256"]) {
            $runtime.passage | Add-Member -NotePropertyName model_sha256 -NotePropertyValue $modelSha
        }
        else {
            $runtime.passage.model_sha256 = $modelSha
        }
        if ($null -ne $runtime.production_binding -and $null -ne $runtime.production_binding.live) {
            if ($null -eq $runtime.production_binding.live.PSObject.Properties["model_sha256"]) {
                $runtime.production_binding.live | Add-Member -NotePropertyName model_sha256 -NotePropertyValue $modelSha
            }
            else {
                $runtime.production_binding.live.model_sha256 = $modelSha
            }
        }
    }
    return [pscustomobject]@{
        mode = "runtime-status"
        input_contract = "remote privacy-safe passage runtime boundary only; no tracks, identities, occupancy, passage events, trigger reasons, recordings, manifest, or samples opened"
        runtime = $runtime
    }
}

function Get-RemoteAuditOpportunityStatus {
    $remote = "$($JetsonDefaults.User)@$($JetsonDefaults.HostName)"
    $sshArgs = @(
        "-i", $JetsonDefaults.KeyPath,
        "-o", "ConnectTimeout=7",
        "-o", "BatchMode=yes",
        "-o", "ServerAliveInterval=5",
        "-o", "ServerAliveCountMax=2",
        "-o", "StrictHostKeyChecking=accept-new",
        $remote
    )
    $repoRoot = $JetsonDefaults.RemotePath.TrimEnd("/")
    $remoteCommand = "cd '$repoRoot' && .venv/bin/python jetson/services/read_validation_audit_opportunities.py"
    $snapshotText = @(& ssh @sshArgs $remoteCommand) -join "`n"
    if ($LASTEXITCODE -ne 0 -or -not $snapshotText.Trim()) {
        throw "Could not read the privacy-safe validation-audit opportunity boundary on the Jetson."
    }
    try {
        $snapshot = $snapshotText | ConvertFrom-Json
    }
    catch {
        throw "Validation-audit opportunity boundary returned invalid JSON: $($_.Exception.Message)"
    }
    if ([string]$snapshot.record_type -ne "validation_audit_opportunity_boundary") {
        throw "Validation-audit opportunity boundary returned an unexpected record type."
    }
    # Older deployed opportunity readers predate explicit on-disk collector
    # provenance. A recorder restart executes the source file currently on disk,
    # which can differ from the already-running process after a selective sync.
    # Fetch only that file hash so policy activation can fail before restart.
    if (-not [string]$snapshot.collector.source_file_sha256) {
        $collectorSource = "$repoRoot/pipeline/src/smartcampus/runtime/automatic_recording.py"
        $hashText = (@(& ssh @sshArgs "sha256sum '$collectorSource'") -join "`n").Trim()
        if ($LASTEXITCODE -ne 0 -or $hashText -notmatch '^([0-9A-Fa-f]{64})\s+') {
            throw "Could not read the privacy-safe on-disk recorder source SHA on the Jetson."
        }
        $sourceSha = $Matches[1].ToLowerInvariant()
        if ($null -eq $snapshot.collector.PSObject.Properties["source_file_sha256"]) {
            $snapshot.collector | Add-Member -NotePropertyName source_file_sha256 -NotePropertyValue $sourceSha
        }
        else {
            $snapshot.collector.source_file_sha256 = $sourceSha
        }
    }
    return $snapshot
}

function Copy-RecordingFile {
    param(
        [Parameter(Mandatory = $true)][string]$Session,
        [Parameter(Mandatory = $true)][string]$Filename,
        [Parameter(Mandatory = $true)][string]$DestinationDir,
        [Parameter(Mandatory = $true)][string]$RemoteRoot,
        [Parameter(Mandatory = $true)][string]$Phase
    )

    $destination = Join-Path $DestinationDir $Filename
    $temporary = "$destination.fetch-$PID-$([guid]::NewGuid().ToString('N')).tmp"
    try {
        Fetch-RemoteFileToPath -Session $Session -Filename $Filename -Destination $temporary -RemoteRoot $RemoteRoot -Phase $Phase
        return Commit-StableFile -Session $Session -Filename $Filename -Staged $temporary -Destination $destination
    }
    finally {
        if (Test-Path -LiteralPath $temporary) {
            Remove-Item -LiteralPath $temporary -Force -ErrorAction SilentlyContinue
        }
    }
}

function Get-RemoteFileHashes {
    param(
        [Parameter(Mandatory = $true)][string]$Session,
        [Parameter(Mandatory = $true)][string[]]$Filenames,
        [Parameter(Mandatory = $true)][string]$RemoteRoot,
        [Parameter(Mandatory = $true)][string]$Phase
    )

    Assert-SafeSessionId $Session
    Assert-SafeRemoteRecordingRoot $RemoteRoot
    if (-not $Filenames.Count) {
        throw "Cannot hash an empty $Phase file set."
    }
    foreach ($filename in $Filenames) {
        if ($filename -notmatch '^[A-Za-z0-9_.-]+$') {
            throw "Unsafe recording filename: $filename"
        }
    }

    $remote = "$($JetsonDefaults.User)@$($JetsonDefaults.HostName)"
    $remotePaths = @(
        $Filenames | ForEach-Object { "'$RemoteRoot/$Session/$_'" }
    )
    $lines = @(
        & ssh @(
            "-i", $JetsonDefaults.KeyPath,
            "-o", "ConnectTimeout=7",
            "-o", "BatchMode=yes",
            "-o", "ServerAliveInterval=5",
            "-o", "ServerAliveCountMax=2",
            "-o", "StrictHostKeyChecking=accept-new",
            $remote,
            ("sha256sum " + ($remotePaths -join " "))
        )
    )
    if ($LASTEXITCODE -ne 0) {
        throw "Could not hash remote $Phase files for session $Session (exit $LASTEXITCODE)"
    }

    $hashes = @{}
    foreach ($line in $lines) {
        if ([string]$line -notmatch '^\s*([0-9A-Fa-f]{64})\s+(.+?)\s*$') {
            throw "Unexpected remote hash output for session ${Session}: $line"
        }
        $filename = Split-Path $Matches[2] -Leaf
        if ($filename -notin $Filenames) {
            throw "Remote hash output named an unexpected file for session ${Session}: $filename"
        }
        $hashes[$filename] = $Matches[1].ToLowerInvariant()
    }
    if ($hashes.Count -ne $Filenames.Count) {
        throw "Remote $Phase hash set is incomplete for session $Session."
    }
    return $hashes
}

function Fetch-RemoteFileToPath {
    param(
        [Parameter(Mandatory = $true)][string]$Session,
        [Parameter(Mandatory = $true)][string]$Filename,
        [Parameter(Mandatory = $true)][string]$Destination,
        [Parameter(Mandatory = $true)][string]$RemoteRoot,
        [Parameter(Mandatory = $true)][string]$Phase
    )
    $remotePath = "$RemoteRoot/$Session/$Filename"
    $remoteSource = "$($JetsonDefaults.User)@$($JetsonDefaults.HostName):$remotePath"
    Invoke-JetsonNative "scp" @(
        "-q",
        "-i", $JetsonDefaults.KeyPath,
        "-o", "ConnectTimeout=7",
        "-o", "BatchMode=yes",
        "-o", "ServerAliveInterval=5",
        "-o", "ServerAliveCountMax=2",
        "-o", "StrictHostKeyChecking=accept-new",
        $remoteSource,
        $Destination
    ) "Could not fetch $Phase $Filename for session $Session"
}

function Commit-StableFile {
    param(
        [Parameter(Mandatory = $true)][string]$Session,
        [Parameter(Mandatory = $true)][string]$Filename,
        [Parameter(Mandatory = $true)][string]$Staged,
        [Parameter(Mandatory = $true)][string]$Destination
    )
    $incomingHash = (Get-FileHash -LiteralPath $Staged -Algorithm SHA256).Hash.ToLowerInvariant()
    $status = "fetched"
    if (Test-Path -LiteralPath $Destination -PathType Leaf) {
        $existingHash = (Get-FileHash -LiteralPath $Destination -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($existingHash -ne $incomingHash) {
            throw "Refusing to replace existing $Destination with different bytes."
        }
        $status = "already-present-identical"
    }
    else {
        Move-Item -LiteralPath $Staged -Destination $Destination
    }
    $item = Get-Item -LiteralPath $Destination
    return [pscustomobject]@{
        session_id = $Session
        file = $Filename
        status = $status
        bytes = [int64]$item.Length
        sha256 = $incomingHash
        path = $Destination
    }
}

function Ensure-FrozenSelectionFile {
    param(
        [Parameter(Mandatory = $true)][string]$Session,
        [Parameter(Mandatory = $true)][string]$Filename,
        [Parameter(Mandatory = $true)]$Expected,
        [Parameter(Mandatory = $true)][string]$DestinationDir,
        [Parameter(Mandatory = $true)][string]$RemoteRoot
    )

    $destination = Join-Path $DestinationDir $Filename
    $expectedHash = ([string]$Expected.sha256).ToLowerInvariant()
    $expectedBytes = [int64]$Expected.bytes
    if (-not $expectedHash) {
        throw "Frozen selection is missing SHA256 for $Session/$Filename."
    }

    if (Test-Path -LiteralPath $destination -PathType Leaf) {
        $item = Get-Item -LiteralPath $destination
        $actualHash = (Get-FileHash -LiteralPath $destination -Algorithm SHA256).Hash.ToLowerInvariant()
        if ([int64]$item.Length -ne $expectedBytes -or $actualHash -ne $expectedHash) {
            throw "Frozen selection media mismatch at $destination. Refusing frozen-media restore."
        }
        return [pscustomobject]@{
            session_id = $Session
            file = $Filename
            status = "frozen-media-present"
            bytes = [int64]$item.Length
            sha256 = $actualHash
            path = $destination
        }
    }

    $temporary = "$destination.restore-$PID-$([guid]::NewGuid().ToString('N')).tmp"
    try {
        Fetch-RemoteFileToPath -Session $Session -Filename $Filename -Destination $temporary -RemoteRoot $RemoteRoot -Phase "frozen-media restore"
        $item = Get-Item -LiteralPath $temporary
        $incomingHash = (Get-FileHash -LiteralPath $temporary -Algorithm SHA256).Hash.ToLowerInvariant()
        if ([int64]$item.Length -ne $expectedBytes -or $incomingHash -ne $expectedHash) {
            throw "Remote $Session/$Filename no longer matches the frozen selection. Refusing restore."
        }
        Move-Item -LiteralPath $temporary -Destination $destination
        return [pscustomobject]@{
            session_id = $Session
            file = $Filename
            status = "frozen-media-restored"
            bytes = $expectedBytes
            sha256 = $expectedHash
            path = $destination
        }
    }
    finally {
        if (Test-Path -LiteralPath $temporary) {
            Remove-Item -LiteralPath $temporary -Force -ErrorAction SilentlyContinue
        }
    }
}

. (Join-Path $repoRoot "jetson\deploy\jetson_env.ps1")
Assert-JetsonClientTools -NeedsScp:($Mode -notin @("inbox", "policy-status", "runtime-status", "opportunities", "recording-inbox"))
if (-not $RemoteRecordingRoot) {
    $RemoteRecordingRoot = "$($JetsonDefaults.RemotePath)/output/automatic_recordings"
}
$RemoteRecordingRoot = $RemoteRecordingRoot.TrimEnd("/")
Assert-SafeRemoteRecordingRoot $RemoteRecordingRoot

if ($Mode -eq "inbox") {
    Get-RemoteAuditInbox -RemoteRoot $RemoteRecordingRoot -ClusterWindowSeconds $FragmentWindowSeconds |
        ConvertTo-Json -Depth 6
    exit 0
}
if ($Mode -eq "policy-status") {
    if (-not $Policy) {
        throw "policy-status requires -Policy."
    }
    Get-RemoteAuditPolicyStatus -PolicyPath $Policy | ConvertTo-Json -Depth 6
    exit 0
}
if ($Mode -eq "runtime-status") {
    Get-RemotePassageRuntimeStatus | ConvertTo-Json -Depth 8
    exit 0
}
if ($Mode -eq "opportunities") {
    Get-RemoteAuditOpportunityStatus | ConvertTo-Json -Depth 8
    exit 0
}
if ($Mode -eq "recording-inbox") {
    Get-RemoteRecordingInbox -RemoteRoot $RemoteRecordingRoot |
        ConvertTo-Json -Depth 6
    exit 0
}

$mediaRoot = Resolve-RepoPath $Media
New-Item -ItemType Directory -Force -Path $mediaRoot | Out-Null

$selectionHash = $null
$truthHash = $null
$sessionIds = @()
$filenames = @()
$phase = ""

if ($Mode -in @("audit", "blind")) {
    if (-not $SessionId) {
        throw "$Mode transfer requires -SessionId."
    }
    Assert-SafeSessionId $SessionId
    $sessionIds = @($SessionId)
    if ($Mode -eq "audit") {
        $filenames = $auditPreTruthFiles
        $phase = "pre-truth audit"
    }
    else {
        $filenames = $genericPreTruthFiles
        $phase = "pre-truth completed recording"

        # A completed validation audit also carries the generic completion
        # marker. Never let the ordinary-media path strip its stronger audit
        # provenance by copying only the generic file set.
        $remote = "$($JetsonDefaults.User)@$($JetsonDefaults.HostName)"
        $auditProbe = @(
            & ssh @(
                "-i", $JetsonDefaults.KeyPath,
                "-o", "ConnectTimeout=7",
                "-o", "BatchMode=yes",
                "-o", "ServerAliveInterval=5",
                "-o", "ServerAliveCountMax=2",
                "-o", "StrictHostKeyChecking=accept-new",
                $remote,
                "if [ -e '$RemoteRecordingRoot/$SessionId/validation_audit.marker' ]; then printf present; else printf absent; fi"
            )
        ) -join ""
        if ($LASTEXITCODE -ne 0 -or $auditProbe -notin @("present", "absent")) {
            throw "Could not verify ordinary-recording provenance for session $SessionId."
        }
        if ($auditProbe -eq "present") {
            throw "Refusing ordinary pre-truth fetch for validation audit $SessionId. Use fetch-audit so audit provenance stays intact."
        }
    }

    $destinationDir = Join-Path $mediaRoot $SessionId
    foreach ($forbidden in $candidateOutputFiles) {
        if (Test-Path -LiteralPath (Join-Path $destinationDir $forbidden) -PathType Leaf) {
            throw "Refusing pre-truth recording fetch: candidate-output file already exists: $destinationDir\$forbidden"
        }
    }
}
else {
    if (-not $Selection) {
        throw "$Mode transfer requires -Selection."
    }
    $selectionPath = Resolve-RepoPath $Selection
    if (-not (Test-Path -LiteralPath $selectionPath -PathType Leaf)) {
        throw "Frozen selection does not exist: $selectionPath"
    }
    $selectionHash = (Get-FileHash -LiteralPath $selectionPath -Algorithm SHA256).Hash.ToLowerInvariant()
    $selectionPayload = Get-Content -LiteralPath $selectionPath -Raw -Encoding UTF8 | ConvertFrom-Json
    if ($Mode -eq "media") {
        $sessionIds = @(
            $selectionPayload.selected_media |
                ForEach-Object { [string]$_.session_id } |
                Where-Object { $_ } |
                Sort-Object -Unique
        )
        if (-not $sessionIds.Count) {
            throw "Refusing frozen-media restore: selection contains no selected_media sessions."
        }
        $phase = "frozen pre-truth media"
    }
    else {
        if (-not $Truth) {
            throw "Live transfer requires both -Selection and -Truth."
        }
        $truthPath = Resolve-RepoPath $Truth
        if (-not (Test-Path -LiteralPath $truthPath -PathType Leaf)) {
            throw "Frozen truth does not exist: $truthPath"
        }
        $truthHash = (Get-FileHash -LiteralPath $truthPath -Algorithm SHA256).Hash.ToLowerInvariant()
        $truthPayload = Get-Content -LiteralPath $truthPath -Raw -Encoding UTF8 | ConvertFrom-Json
        $truthSelectionHash = [string]$truthPayload.selection.sha256
        if ($truthSelectionHash.ToLowerInvariant() -ne $selectionHash) {
            throw "Refusing live-output fetch: truth is bound to a different frozen selection."
        }
        if (-not [bool]$truthPayload.truth_frozen_before_live_output_review) {
            throw "Refusing live-output fetch: truth does not assert truth_frozen_before_live_output_review=true."
        }
        $sessionIds = @(
            $truthPayload.reviewed_segments |
                ForEach-Object { [string]$_.session_id } |
                Where-Object { $_ } |
                Sort-Object -Unique
        )
        if (-not $sessionIds.Count) {
            throw "Refusing live-output fetch: truth contains no reviewed sessions."
        }
        # The sample filename is manifest-declared. Fetching a hard-coded
        # samples.jsonl here would make compressed closed sessions impossible
        # and, worse, could silently hydrate the wrong candidate output.
        $filenames = @("manifest.json")
        $phase = "post-truth live-output"
    }
    foreach ($id in $sessionIds) {
        Assert-SafeSessionId $id
    }
}

$fetched = @()
if ($Mode -in @("audit", "blind")) {
    # The completion sentinel is written only after the writer thread drains.
    # Hash the closed remote file set first so an already-fetched identical local
    # copy does not have to cross the network again. Missing files are still
    # staged as one set before any of them are committed locally.
    $session = $sessionIds[0]
    $destinationDir = Join-Path $mediaRoot $session
    New-Item -ItemType Directory -Force -Path $destinationDir | Out-Null
    $remoteHashes = Get-RemoteFileHashes -Session $session -Filenames $filenames -RemoteRoot $RemoteRecordingRoot -Phase $phase
    $emptySha256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    $requiredMarkers = if ($Mode -eq "audit") {
        @("validation_audit.marker", $auditCompleteMarker)
    }
    else {
        @($genericCompleteMarker)
    }
    foreach ($markerName in $requiredMarkers) {
        if ([string]$remoteHashes[$markerName] -ne $emptySha256) {
            throw "Refusing pre-truth recording fetch: remote $markerName is not empty."
        }
    }

    $missingFilenames = @()
    foreach ($filename in $filenames) {
        $destination = Join-Path $destinationDir $filename
        if (Test-Path -LiteralPath $destination -PathType Leaf) {
            $existingHash = (Get-FileHash -LiteralPath $destination -Algorithm SHA256).Hash.ToLowerInvariant()
            if ($existingHash -ne [string]$remoteHashes[$filename]) {
                throw "Refusing to replace existing $destination with different bytes."
            }
            $item = Get-Item -LiteralPath $destination
            $fetched += [pscustomobject]@{
                session_id = $session
                file = $filename
                status = "already-present-identical"
                bytes = [int64]$item.Length
                sha256 = $existingHash
                path = $destination
            }
        }
        else {
            $missingFilenames += $filename
        }
    }

    if (-not $missingFilenames.Count) {
        # All candidate-blind files are already present and match the closed
        # remote audit exactly. There is nothing useful to transfer again.
    }
    else {
    $stageRoot = Join-Path $mediaRoot ".pretruth-fetch-$PID-$([guid]::NewGuid().ToString('N'))"
    New-Item -ItemType Directory -Force -Path $stageRoot | Out-Null
    try {
        foreach ($filename in $missingFilenames) {
            Fetch-RemoteFileToPath -Session $session -Filename $filename -Destination (Join-Path $stageRoot $filename) -RemoteRoot $RemoteRecordingRoot -Phase $phase
            $stagedHash = (Get-FileHash -LiteralPath (Join-Path $stageRoot $filename) -Algorithm SHA256).Hash.ToLowerInvariant()
            if ($stagedHash -ne [string]$remoteHashes[$filename]) {
                throw "Remote $session/$filename changed while the pre-truth transfer was in progress."
            }
        }
        foreach ($filename in $missingFilenames) {
            $fetched += Commit-StableFile -Session $session -Filename $filename -Staged (Join-Path $stageRoot $filename) -Destination (Join-Path $destinationDir $filename)
        }
    }
    finally {
        Remove-Item -LiteralPath $stageRoot -Recurse -Force -ErrorAction SilentlyContinue
    }
    }
}
else {
    $selectedMediaBySession = @{}
    foreach ($row in @($selectionPayload.selected_media)) {
        $selectedMediaBySession[[string]$row.session_id] = $row.files
    }
    foreach ($session in $sessionIds) {
        $destinationDir = Join-Path $mediaRoot $session
        New-Item -ItemType Directory -Force -Path $destinationDir | Out-Null
        if (-not $selectedMediaBySession.ContainsKey($session)) {
            throw "Frozen selection does not contain selected_media for session $session."
        }
        if ($Mode -eq "media") {
            foreach ($forbidden in $candidateOutputFiles) {
                $candidatePath = Join-Path $destinationDir $forbidden
                if (Test-Path -LiteralPath $candidatePath -PathType Leaf) {
                    throw "Refusing frozen-media restore: candidate-output file already exists: $candidatePath"
                }
            }
        }
        $expectedFiles = $selectedMediaBySession[$session]
        foreach ($property in $expectedFiles.PSObject.Properties) {
            if ($property.Name -notin $safePreTruthFiles) {
                throw "Refusing frozen-media restore: selection contains non-pre-truth file $session/$($property.Name)."
            }
            $fetched += Ensure-FrozenSelectionFile -Session $session -Filename $property.Name -Expected $property.Value -DestinationDir $destinationDir -RemoteRoot $RemoteRecordingRoot
        }
        if ($Mode -eq "live") {
            $fetched += Copy-RecordingFile -Session $session -Filename "manifest.json" -DestinationDir $destinationDir -RemoteRoot $RemoteRecordingRoot -Phase $phase
            $localManifestPath = Join-Path $destinationDir "manifest.json"
            try {
                $liveManifest = Get-Content -LiteralPath $localManifestPath -Raw -Encoding UTF8 | ConvertFrom-Json
            }
            catch {
                throw "Refusing live-output fetch: $session/manifest.json is invalid JSON: $($_.Exception.Message)"
            }
            $samplesFilename = [string]$liveManifest.samples_file
            if (-not $samplesFilename) {
                $samplesFilename = "samples.jsonl"
            }
            if ($samplesFilename -notin $allowedSampleSidecars) {
                throw "Refusing live-output fetch: $session/manifest.json declares unsupported samples_file '$samplesFilename'."
            }
            foreach ($candidateSidecar in $allowedSampleSidecars) {
                if ($candidateSidecar -eq $samplesFilename) {
                    continue
                }
                $unexpectedLocalSidecar = Join-Path $destinationDir $candidateSidecar
                if (Test-Path -LiteralPath $unexpectedLocalSidecar -PathType Leaf) {
                    throw "Refusing live-output fetch: undeclared candidate sidecar already exists: $unexpectedLocalSidecar"
                }
            }
            $fetched += Copy-RecordingFile -Session $session -Filename $samplesFilename -DestinationDir $destinationDir -RemoteRoot $RemoteRecordingRoot -Phase $phase
        }
        else {
            foreach ($filename in $filenames) {
                $fetched += Copy-RecordingFile -Session $session -Filename $filename -DestinationDir $destinationDir -RemoteRoot $RemoteRecordingRoot -Phase $phase
            }
        }
    }
}

if ($Mode -in @("audit", "blind", "media")) {
    foreach ($session in $sessionIds) {
        foreach ($forbidden in $candidateOutputFiles) {
            $candidatePath = Join-Path (Join-Path $mediaRoot $session) $forbidden
            if (Test-Path -LiteralPath $candidatePath -PathType Leaf) {
                throw "Pre-truth transfer invariant failed: candidate-output file appeared: $candidatePath"
            }
        }
    }
}

[pscustomobject]@{
    mode = $Mode
    selection_sha256 = $selectionHash
    truth_sha256 = $truthHash
    session_count = $sessionIds.Count
    files = $fetched
} | ConvertTo-Json -Depth 5
