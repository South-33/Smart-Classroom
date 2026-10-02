param()

$repoRoot = Resolve-Path (Join-Path $PSScriptRoot "..\..")
$envFile = Join-Path $repoRoot ".codex\jetson.env"
$defaults = @{
    HostName = "jetson"
    HostCandidates = @("jetson")
    User = $env:USERNAME
    KeyPath = "$env:USERPROFILE\.ssh\id_ed25519"
    RemotePath = "/home/$($env:USERNAME)/SmartCampus"
}

if (Test-Path $envFile) {
    Get-Content $envFile | ForEach-Object {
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
        $payload = [System.Text.UTF8Encoding]::new($false).GetBytes($ScriptText)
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
