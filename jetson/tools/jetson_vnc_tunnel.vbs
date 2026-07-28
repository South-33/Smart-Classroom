Option Explicit

Dim shell, fileSystem, scriptDirectory, tunnelScript, command
Set shell = CreateObject("WScript.Shell")
Set fileSystem = CreateObject("Scripting.FileSystemObject")

scriptDirectory = fileSystem.GetParentFolderName(WScript.ScriptFullName)
tunnelScript = fileSystem.BuildPath(scriptDirectory, "jetson_vnc_tunnel.ps1")
command = "powershell.exe -NoProfile -NonInteractive -ExecutionPolicy Bypass -File " _
    & Chr(34) & tunnelScript & Chr(34)

' Window style 0 keeps the long-running supervisor completely background-only.
shell.Run command, 0, True
