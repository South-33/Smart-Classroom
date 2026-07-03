param(
    [Parameter(Mandatory = $true, Position = 0)]
    [string]$Command,
    [string]$HostName,
    [string]$User,
    [string]$KeyPath
)

$ErrorActionPreference = "Stop"

. $PSScriptRoot\jetson_env.ps1
$HostName = if ($HostName) { $HostName } else { $JetsonDefaults.HostName }
$User = if ($User) { $User } else { $JetsonDefaults.User }
$KeyPath = if ($KeyPath) { $KeyPath } else { $JetsonDefaults.KeyPath }

ssh -i $KeyPath -o StrictHostKeyChecking=accept-new "$User@$HostName" $Command
