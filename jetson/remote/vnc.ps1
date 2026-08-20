<#
.SYNOPSIS
Open the independent SmartCampus operator desktop through a secure SSH tunnel.

.DESCRIPTION
The fallback operator session is a stable 1920x1080 virtual desktop on Jetson
port 5901 and local port 5904. It is started on demand so Xvfb/x11vnc do not
consume resources during normal remote-client use. `screen` opens the physical
display mirror on Jetson port 5900 through the legacy local port 5902.
#>
param(
    [Parameter(Position = 0)]
    [ValidateSet("open", "screen", "install", "uninstall", "status")]
    [string]$Mode = "open"
)

$ErrorActionPreference = "Stop"
. (Join-Path $PSScriptRoot "..\deploy\jetson_env.ps1")
Assert-JetsonClientTools

$taskName = "SmartCampus Jetson VNC Tunnel"
$tunnelLauncher = Join-Path $PSScriptRoot "vnc_tunnel.vbs"
$windowsScriptHost = Join-Path $env:SystemRoot "System32\wscript.exe"

function Install-VncTunnelTask {
    $existingTask = Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue
    if ($null -ne $existingTask) {
        Stop-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue
    }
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
}

function Test-VncTunnelTaskCurrent {
    $task = Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue
    if ($null -eq $task) { return $false }
    $expectedLauncher = [IO.Path]::GetFullPath($tunnelLauncher)
    return @($task.Actions | Where-Object {
        $_.Execute -eq $windowsScriptHost -and $_.Arguments -like "*$expectedLauncher*"
    }).Count -gt 0
}

function Test-LocalVncPort {
    param([int]$Port)
    $client = [Net.Sockets.TcpClient]::new()
    try {
        $pending = $client.BeginConnect("127.0.0.1", $Port, $null, $null)
        if (-not $pending.AsyncWaitHandle.WaitOne(400, $false)) { return $false }
        $client.EndConnect($pending)
        return $true
    }
    catch { return $false }
    finally { $client.Dispose() }
}

if ($Mode -eq "install") {
    Install-VncTunnelTask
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
        if (-not (Test-VncTunnelTaskCurrent)) {
            Write-Host "VNC autostart: legacy path; run '.\dev.ps1 jetson vnc install' to repair it"
        }
        elseif ($task.State -eq "Running") {
            Write-Host "VNC autostart: running"
        }
        else {
            Write-Host ("VNC autostart: {0}; last exit code {1}" -f $task.State, $info.LastTaskResult)
        }
    }
    Write-Host ("Operator tunnel : {0}" -f $(if (Test-LocalVncPort -Port 5904) { "ready" } else { "not ready" }))
    Write-Host ("Physical tunnel : {0}" -f $(if (Test-LocalVncPort -Port 5902) { "ready" } else { "not ready" }))
    exit 0
}

if ($Mode -eq "open" -and -not (Test-VncTunnelTaskCurrent)) {
    $staleTask = Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue
    if ($null -ne $staleTask) {
        Write-Host "Refreshing the VNC autostart task after the Jetson tooling move."
        Install-VncTunnelTask
        Start-Sleep -Milliseconds 300
    }
}

$localPort = if ($Mode -eq "screen") { 5902 } else { 5904 }
$remotePort = if ($Mode -eq "screen") { 5900 } else { 5901 }
$sessionLabel = if ($Mode -eq "screen") { "physical screen" } else { "operator desktop" }

if ($Mode -eq "open") {
    & ssh.exe -T `
        -i $JetsonDefaults.KeyPath `
        -o ConnectTimeout=7 `
        -o StrictHostKeyChecking=accept-new `
        "$($JetsonDefaults.User)@$($JetsonDefaults.HostName)" `
        "systemctl --user start smartcampus-operator-display.service smartcampus-operator.service"
    if ($LASTEXITCODE -ne 0) {
        throw "Could not start the fallback SmartCampus operator desktop on the Jetson."
    }
}

if (-not (Test-LocalVncPort -Port $localPort)) {
    $sshArgs = @(
        "-N", "-T",
        "-L", "127.0.0.1:${localPort}:127.0.0.1:${remotePort}",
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
        if (Test-LocalVncPort -Port $localPort) { $ready = $true; break }
    }
    if (-not $ready) {
        if (-not $process.HasExited) { Stop-Process -Id $process.Id }
        throw "Could not create the VNC tunnel through $($JetsonDefaults.HostName). Run '.\dev.ps1 jetson doctor' to check SSH authorization."
    }
    Write-Host ("VNC tunnel ready: localhost:{0} -> {1}:localhost:{2} (PID {3})" -f $localPort, $JetsonDefaults.HostName, $remotePort, $process.Id)
}
else {
    Write-Host "Reusing the VNC tunnel already listening on localhost:$localPort."
}

$viewerCandidates = @(@(
    (Get-Command "vncviewer.exe" -ErrorAction SilentlyContinue).Source,
    (Join-Path $env:ProgramFiles "TigerVNC\vncviewer.exe"),
    (Join-Path ${env:ProgramFiles(x86)} "TigerVNC\vncviewer.exe")
) | Where-Object { $_ -and (Test-Path -LiteralPath $_ -PathType Leaf) } | Select-Object -Unique)

if ($viewerCandidates.Count) {
    Start-Process -FilePath $viewerCandidates[0] -ArgumentList "-Scale=AutoFit", "127.0.0.1:$localPort"
    Write-Host "TigerVNC opened the $sessionLabel."
}
else {
    Write-Host "TigerVNC was not found; connect any VNC viewer to 127.0.0.1:$localPort."
}
