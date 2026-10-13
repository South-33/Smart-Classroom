param()

$repoRoot = Resolve-Path (Join-Path $PSScriptRoot "..\..")
$defaults = @{
    HostName = "jetson"
    HostCandidates = @("jetson")
    User = $env:USERNAME
    KeyPath = "$env:USERPROFILE\.ssh\id_ed25519"
    RemotePath = "/home/$($env:USERNAME)/SmartCampus"
}

function Get-JetsonEnvFiles {
    param([string]$WorktreeRoot)

    # Machine-local access settings are ignored by Git. Linked worktrees do
    # not automatically contain them, so inherit the file from Git's common
    # checkout before applying an optional worktree-local override.
    $candidates = @()
    try {
        $commonGitDir = (& git -C $WorktreeRoot rev-parse --path-format=absolute --git-common-dir 2>$null).Trim()
        if ($LASTEXITCODE -eq 0 -and $commonGitDir) {
            $commonRoot = Split-Path -Parent $commonGitDir
            $shared = Join-Path $commonRoot ".codex\jetson.env"
            if (Test-Path -LiteralPath $shared -PathType Leaf) {
                $candidates += $shared
            }
        }
    }
    catch {
        # Git discovery is convenience only. A normal checkout can still use
        # its local .codex/jetson.env below.
    }

    $local = Join-Path $WorktreeRoot ".codex\jetson.env"
    if (Test-Path -LiteralPath $local -PathType Leaf) {
        $candidates += $local
    }
    return @($candidates | Select-Object -Unique)
}

$envFiles = @(Get-JetsonEnvFiles -WorktreeRoot $repoRoot)
foreach ($envFile in $envFiles) {
    Get-Content -LiteralPath $envFile | ForEach-Object {
        $line = $_.Trim()
        if (-not $line -or $line.StartsWith("#") -or -not $line.Contains("=")) {
            return
        }
        $parts = $line.Split("=", 2)
        $name = $parts[0].Trim()
        $value = $parts[1].Trim()
        switch ($name) {
            "JETSON_HOST" { $defaults.HostName = $value }
            "JETSON_HOSTS" { $defaults.HostCandidates = @($value.Split(",") | ForEach-Object { $_.Trim() } | Where-Object { $_ }) }
            "JETSON_USER" { $defaults.User = $value }
            "JETSON_SSH_KEY" { $defaults.KeyPath = $value }
            "JETSON_REMOTE_PATH" { $defaults.RemotePath = $value }
        }
    }
}
$defaults["ConfigFiles"] = $envFiles

$processOverrides = @{
    HostName = $env:SMARTCAMPUS_JETSON_HOST
    User = $env:SMARTCAMPUS_JETSON_USER
    KeyPath = $env:SMARTCAMPUS_JETSON_SSH_KEY
    RemotePath = $env:SMARTCAMPUS_JETSON_REMOTE_PATH
}
foreach ($name in $processOverrides.Keys) {
    if ($processOverrides[$name]) {
        $defaults[$name] = $processOverrides[$name]
    }
}

function Test-JetsonSshEndpoint {
    param([string]$HostName, [int]$TimeoutMilliseconds = 700)
    $client = [Net.Sockets.TcpClient]::new()
    try {
        $pending = $client.BeginConnect($HostName, 22, $null, $null)
        if (-not $pending.AsyncWaitHandle.WaitOne($TimeoutMilliseconds, $false)) { return $false }
        $client.EndConnect($pending)
        return $true
    }
    catch { return $false }
    finally { $client.Dispose() }
}

if ($env:SMARTCAMPUS_JETSON_HOST) {
    $defaults.HostCandidates = @($env:SMARTCAMPUS_JETSON_HOST)
}
else {
    $configured = @($defaults.HostCandidates)
    if ($defaults.HostName -and $defaults.HostName -notin $configured) {
        $configured += $defaults.HostName
    }
    $defaults.HostCandidates = @($configured | Select-Object -Unique)
}

$selectedHost = $null
foreach ($candidate in $defaults.HostCandidates) {
    if (Test-JetsonSshEndpoint -HostName $candidate) {
        $selectedHost = $candidate
        break
    }
}
if ($selectedHost) {
    $defaults.HostName = $selectedHost
}
elseif ($defaults.HostCandidates.Count) {
    $defaults.HostName = $defaults.HostCandidates[0]
}

$script:JetsonDefaults = [pscustomobject]$defaults

function Assert-JetsonClientTools {
    param(
        [string]$KeyPath = $JetsonDefaults.KeyPath,
        [switch]$NeedsScp,
        [switch]$NeedsTar
    )

    $required = @("ssh")
    if ($NeedsScp) { $required += "scp" }
    if ($NeedsTar) { $required += "tar" }
    foreach ($command in $required) {
        if (-not (Get-Command $command -ErrorAction SilentlyContinue)) {
            throw "Required command '$command' is not available on PATH."
        }
    }
    if (-not (Test-Path -LiteralPath $KeyPath -PathType Leaf)) {
        throw "Jetson SSH key not found: $KeyPath. Copy jetson/env.example to .codex/jetson.env and set the local values."
    }
}

function Invoke-JetsonNative {
    param(
        [Parameter(Mandatory = $true)]
        [string]$Program,
        [Parameter(Mandatory = $true)]
        [string[]]$Arguments,
        [Parameter(Mandatory = $true)]
        [string]$FailureMessage
    )
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$FailureMessage (exit $LASTEXITCODE)"
    }
}

function ConvertTo-WindowsProcessArgument {
    param([AllowEmptyString()][string]$Value)

    if ($Value.Length -eq 0) { return '""' }
    if ($Value -notmatch '[\s"]') { return $Value }

    $quoted = [System.Text.StringBuilder]::new()
    [void]$quoted.Append('"')
    $backslashes = 0
    foreach ($character in $Value.ToCharArray()) {
        if ($character -eq '\') {
            $backslashes += 1
            continue
        }
        if ($character -eq '"') {
            [void]$quoted.Append('\' * (2 * $backslashes + 1))
            [void]$quoted.Append('"')
        }
        else {
            if ($backslashes) { [void]$quoted.Append('\' * $backslashes) }
            [void]$quoted.Append($character)
        }
        $backslashes = 0
    }
    if ($backslashes) { [void]$quoted.Append('\' * (2 * $backslashes)) }
    [void]$quoted.Append('"')
    return $quoted.ToString()
}

function Invoke-JetsonSshScript {
    param(
        [Parameter(Mandatory = $true)]
        [string]$ScriptText,
        [string]$HostName = $JetsonDefaults.HostName,
        [string]$User = $JetsonDefaults.User,
        [string]$KeyPath = $JetsonDefaults.KeyPath,
        [string]$FailureMessage = "Jetson command failed",
        [switch]$CaptureOutput
    )

    Assert-JetsonClientTools -KeyPath $KeyPath
    # A killed local SSH client does not reliably reap the remote `bash -s`
    # process on this Jetson. Long TensorRT/model probes can otherwise become
    # PID-1 orphans and keep consuming device memory after the caller has
    # failed. Run the payload in its own session/process group and keep a tiny
    # remote watchdog tied to the original sshd session parent. Normal payload
    # exit preserves the historical status/output contract; an SSH disconnect
    # terminates only this streamed command's process group. Processes launched
    # by systemd are owned by systemd and are intentionally outside that group.
    $payloadBase64 = [Convert]::ToBase64String(
        [System.Text.UTF8Encoding]::new($false).GetBytes($ScriptText)
    )
    $supervisedScript = @'
set -euo pipefail
command -v setsid >/dev/null 2>&1 || {
    echo "SmartCampus remote command supervision requires setsid" >&2
    exit 97
}

payload_file="$(mktemp /tmp/smartcampus-ssh-payload.XXXXXX)"
payload_pid=""
watchdog_pid=""
ssh_parent_pid="$PPID"
ssh_parent_start="$(awk '{print $22}' "/proc/$ssh_parent_pid/stat" 2>/dev/null || true)"

terminate_payload() {
    if [[ -z "${payload_pid:-}" ]] || ! kill -0 "$payload_pid" 2>/dev/null; then
        return 0
    fi
    kill -TERM -- "-$payload_pid" 2>/dev/null || kill -TERM "$payload_pid" 2>/dev/null || true
    for _ in 1 2 3 4 5 6 7 8 9 10; do
        if ! kill -0 "$payload_pid" 2>/dev/null; then
            return 0
        fi
        sleep 0.2
    done
    kill -KILL -- "-$payload_pid" 2>/dev/null || kill -KILL "$payload_pid" 2>/dev/null || true
}

cleanup_supervisor() {
    status=$?
    trap - EXIT HUP INT TERM
    if [[ -n "${watchdog_pid:-}" ]]; then
        kill "$watchdog_pid" 2>/dev/null || true
        wait "$watchdog_pid" 2>/dev/null || true
    fi
    terminate_payload
    rm -f "$payload_file"
    exit "$status"
}
trap cleanup_supervisor EXIT HUP INT TERM

printf '%s' '__SMARTCAMPUS_PAYLOAD_BASE64__' | base64 -d > "$payload_file"
setsid bash "$payload_file" &
payload_pid=$!

(
    trap '' HUP INT TERM
    while true; do
        current_start="$(awk '{print $22}' "/proc/$ssh_parent_pid/stat" 2>/dev/null || true)"
        if [[ -z "$ssh_parent_start" || "$current_start" != "$ssh_parent_start" ]]; then
            terminate_payload
            exit 0
        fi
        if ! kill -0 "$payload_pid" 2>/dev/null; then
            exit 0
        fi
        sleep 0.5
    done
) &
watchdog_pid=$!

set +e
wait "$payload_pid"
status=$?
set -e
payload_pid=""
kill "$watchdog_pid" 2>/dev/null || true
wait "$watchdog_pid" 2>/dev/null || true
watchdog_pid=""
rm -f "$payload_file"
trap - EXIT HUP INT TERM
exit "$status"
'@
    $supervisedScript = $supervisedScript.Replace(
        "__SMARTCAMPUS_PAYLOAD_BASE64__",
        $payloadBase64
    )
    $arguments = @(
        "-T",
        "-i", $KeyPath,
        "-o", "ConnectTimeout=7",
        "-o", "StrictHostKeyChecking=accept-new",
        "$User@$HostName",
        "bash -s"
    )
    $startInfo = [System.Diagnostics.ProcessStartInfo]::new()
    $startInfo.FileName = "ssh"
    $startInfo.RedirectStandardOutput = [bool]$CaptureOutput
    $startInfo.Arguments = ($arguments | ForEach-Object {
        ConvertTo-WindowsProcessArgument $_
    }) -join " "
    $startInfo.UseShellExecute = $false
    $startInfo.RedirectStandardInput = $true
    $startInfo.CreateNoWindow = $true

    $process = [System.Diagnostics.Process]::new()
    $process.StartInfo = $startInfo
    try {
        if (-not $process.Start()) {
            throw "Could not start ssh."
        }
        $outputTask = if ($CaptureOutput) { $process.StandardOutput.ReadToEndAsync() } else { $null }
        $payload = [System.Text.UTF8Encoding]::new($false).GetBytes($supervisedScript)
        $process.StandardInput.BaseStream.Write($payload, 0, $payload.Length)
        $process.StandardInput.BaseStream.Close()
        $process.WaitForExit()
        if ($process.ExitCode -ne 0) {
            throw "$FailureMessage (exit $($process.ExitCode))"
        }
        if ($CaptureOutput) { $outputTask.GetAwaiter().GetResult() }
    }
    finally {
        $process.Dispose()
    }
}
