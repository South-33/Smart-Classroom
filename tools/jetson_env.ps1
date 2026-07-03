param()

$repoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
$envFile = Join-Path $repoRoot ".codex\jetson.env"
$defaults = @{
    HostName = "100.80.147.100"
    User = "jetsonnum"
    KeyPath = "$env:USERPROFILE\.ssh\jetson_orin_nano_codex_ed25519"
    RemotePath = "/home/jetsonnum/SmartCampus2"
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
            "JETSON_USER" { $defaults.User = $value }
            "JETSON_SSH_KEY" { $defaults.KeyPath = $value }
            "JETSON_REMOTE_PATH" { $defaults.RemotePath = $value }
        }
    }
}

$script:JetsonDefaults = [pscustomobject]$defaults
