<#
.SYNOPSIS
Open the Jetson's physical GNOME desktop through a secure SSH tunnel.

.DESCRIPTION
Selects the first reachable configured Jetson route, reuses an existing local
port 5902 tunnel when present, or starts a hidden SSH tunnel from local 5902 to
the Jetson-local x11vnc listener on port 5900. TigerVNC is launched when found.
#>
param(
    [Parameter(Position = 0)]
    [ValidateSet("open", "install", "uninstall", "status")]
    [string]$Mode = "open"
)

$ErrorActionPreference = "Stop"
. $PSScriptRoot\jetson_env.ps1
Assert-JetsonClientTools

$taskName = "SmartCampus Jetson VNC Tunnel"
$tunnelLauncher = Join-Path $PSScriptRoot "jetson_vnc_tunnel.vbs"

function Test-LocalVncPort {
    $client = [Net.Sockets.TcpClient]::new()
    try {
        $pending = $client.BeginConnect("127.0.0.1", 5902, $null, $null)
        if (-not $pending.AsyncWaitHandle.WaitOne(400, $false)) { return $false }
        $client.EndConnect($pending)
        return $true
    }
    catch { return $false }
    finally { $client.Dispose() }
}

if ($Mode -eq "install") {
    $existingTask = Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue
    if ($null -ne $existingTask) {
        Stop-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue
    }
    $windowsScriptHost = Join-Path $env:SystemRoot "System32\wscript.exe"
    $taskArguments = "//B //Nologo `"$tunnelLauncher`""
    $action = New-ScheduledTaskAction -Execute $windowsScriptHost -Argument $taskArguments
    $trigger = New-ScheduledTaskTrigger -AtLogOn -User $env:USERNAME
    $settings = New-ScheduledTaskSettingsSet `
        -AllowStartIfOnBatteries `
        -DontStopIfGoingOnBatteries `
        -StartWhenAvailable `
        -ExecutionTimeLimit ([TimeSpan]::Zero) `
        -MultipleInstances IgnoreNew
    Register-ScheduledTask `
        -TaskName $taskName `
        -Action $action `
        -Trigger $trigger `
        -Settings $settings `
        -Description "Keep the localhost SSH tunnel to the SmartCampus Jetson VNC server available." `
        -Force | Out-Null
    Start-ScheduledTask -TaskName $taskName
    Write-Host "Installed and started the Windows logon VNC tunnel supervisor."
    exit 0
}

if ($Mode -eq "uninstall") {
    $task = Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue
    if ($null -ne $task) {
        Stop-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue
        Unregister-ScheduledTask -TaskName $taskName -Confirm:$false
        Write-Host "Removed the Windows logon VNC tunnel supervisor."
    }
    else {
        Write-Host "The Windows logon VNC tunnel supervisor is not installed."
    }
    exit 0
}

if ($Mode -eq "status") {
    $task = Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue
    if ($null -eq $task) {
        Write-Host "VNC autostart: not installed"
    }
    else {
        $info = Get-ScheduledTaskInfo -TaskName $taskName
        if ($task.State -eq "Running") {
            Write-Host "VNC autostart: running"
        }
        else {
            Write-Host ("VNC autostart: {0}; last exit code {1}" -f $task.State, $info.LastTaskResult)
        }
    }
    Write-Host ("Local tunnel : {0}" -f $(if (Test-LocalVncPort) { "ready" } else { "not ready" }))
    exit 0
}

if (-not (Test-LocalVncPort)) {
    $sshArgs = @(
        "-N", "-T",
        "-L", "127.0.0.1:5902:127.0.0.1:5900",
        "-o", "ExitOnForwardFailure=yes",
        "-o", "ServerAliveInterval=30",
        "-o", "ServerAliveCountMax=3",
        "-o", "StrictHostKeyChecking=accept-new",
        "-i", $JetsonDefaults.KeyPath,
        "$($JetsonDefaults.User)@$($JetsonDefaults.HostName)"
    )
    $process = Start-Process -FilePath "ssh.exe" -ArgumentList $sshArgs -WindowStyle Hidden -PassThru
    $ready = $false
    foreach ($attempt in 1..20) {
        Start-Sleep -Milliseconds 250
        if ($process.HasExited) { break }
        if (Test-LocalVncPort) { $ready = $true; break }
    }
    if (-not $ready) {
        if (-not $process.HasExited) { Stop-Process -Id $process.Id }
        throw "Could not create the VNC tunnel through $($JetsonDefaults.HostName). Run '.\dev.ps1 jetson doctor' to check SSH authorization."
    }
    Write-Host ("VNC tunnel ready: localhost:5902 -> {0}:localhost:5900 (PID {1})" -f $JetsonDefaults.HostName, $process.Id)
}
else {
    Write-Host "Reusing the VNC tunnel already listening on localhost:5902."
}

$viewerCandidates = @(@(
    (Get-Command "vncviewer.exe" -ErrorAction SilentlyContinue).Source,
    (Join-Path $env:ProgramFiles "TigerVNC\vncviewer.exe"),
    (Join-Path ${env:ProgramFiles(x86)} "TigerVNC\vncviewer.exe")
) | Where-Object { $_ -and (Test-Path -LiteralPath $_ -PathType Leaf) } | Select-Object -Unique)

if ($viewerCandidates.Count) {
    Start-Process -FilePath $viewerCandidates[0] -ArgumentList "127.0.0.1:5902"
    Write-Host "TigerVNC opened."
}
else {
    Write-Host "TigerVNC was not found; connect any VNC viewer to 127.0.0.1:5902."
}
