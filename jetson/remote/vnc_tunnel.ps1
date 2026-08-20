<#
.SYNOPSIS
Keep the localhost Jetson VNC tunnel alive across reboots and network changes.

.DESCRIPTION
This is the non-interactive process used by the Windows logon task. It waits
while another valid local tunnel exists, selects the first reachable configured
Jetson route, and runs SSH in the foreground. When SSH exits, it retries.
#>
param()

$ErrorActionPreference = "Continue"

function Test-LocalVncPort {
    $client = [Net.Sockets.TcpClient]::new()
    try {
        $pending = $client.BeginConnect("127.0.0.1", 5904, $null, $null)
        if (-not $pending.AsyncWaitHandle.WaitOne(400, $false)) { return $false }
        $client.EndConnect($pending)
        return $true
    }
    catch { return $false }
    finally { $client.Dispose() }
}

while ($true) {
    if (Test-LocalVncPort) {
        Start-Sleep -Seconds 3
        continue
    }

    try {
        . (Join-Path $PSScriptRoot "..\deploy\jetson_env.ps1")
        Assert-JetsonClientTools
        $sshArgs = @(
            "-N", "-T",
            "-L", "127.0.0.1:5904:127.0.0.1:5901",
            "-o", "BatchMode=yes",
            "-o", "ExitOnForwardFailure=yes",
            "-o", "ConnectTimeout=5",
            "-o", "ServerAliveInterval=15",
            "-o", "ServerAliveCountMax=2",
            "-o", "StrictHostKeyChecking=accept-new",
            "-i", $JetsonDefaults.KeyPath,
            "$($JetsonDefaults.User)@$($JetsonDefaults.HostName)"
        )
        & ssh @sshArgs
    }
    catch {
        # Network and Jetson availability are expected to change while this
        # background task is alive. The next loop resolves routes again.
    }
    # Network and board availability can change while this background task is
    # alive. Retry quietly without leaving a terminal or busy-looping offline.
    Start-Sleep -Seconds 15
}
