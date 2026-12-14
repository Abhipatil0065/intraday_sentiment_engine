# ---------------------------------------------------------------------------
# Register a Windows Scheduled Task so the Intraday Sentiment Engine starts
# automatically when Windows starts/logs on, restarts if it crashes, and never
# runs more than one copy.
#
# Usage (PowerShell):
#   powershell -ExecutionPolicy Bypass -File scripts\register_engine_task.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\register_engine_task.ps1 -AtBoot
#   powershell -ExecutionPolicy Bypass -File scripts\register_engine_task.ps1 -Unregister
# ---------------------------------------------------------------------------
[CmdletBinding()]
param(
    [switch]$AtBoot,
    [switch]$Unregister
)

$ErrorActionPreference = "Stop"

$taskName   = "IntradaySentiment-Engine"
$scriptRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$projectDir = Split-Path -Parent $scriptRoot
$pythonExe  = Join-Path $projectDir ".venv\Scripts\python.exe"
$pythonwExe = Join-Path $projectDir ".venv\Scripts\pythonw.exe"
$runnerExe  = if (Test-Path -LiteralPath $pythonwExe) { $pythonwExe } else { $pythonExe }

if ($Unregister) {
    $existing = Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue
    if ($existing) {
        Unregister-ScheduledTask -TaskName $taskName -Confirm:$false
        Write-Host "Removed scheduled task: $taskName"
    } else {
        Write-Host "Not registered: $taskName"
    }
    return
}

if (-not (Test-Path -LiteralPath $runnerExe)) {
    throw "Virtualenv Python executable not found at $pythonExe"
}

$action = New-ScheduledTaskAction `
    -Execute $runnerExe `
    -Argument "run.py --api --watchdog" `
    -WorkingDirectory $projectDir

if ($AtBoot) {
    $trigger = New-ScheduledTaskTrigger -AtStartup
} else {
    $trigger = New-ScheduledTaskTrigger -AtLogOn -User $env:USERNAME
}
$trigger.Delay = "PT30S"

$settings = New-ScheduledTaskSettingsSet `
    -StartWhenAvailable `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries `
    -ExecutionTimeLimit (New-TimeSpan -Hours 0) `
    -RestartCount 999 `
    -RestartInterval (New-TimeSpan -Minutes 1) `
    -MultipleInstances IgnoreNew

Register-ScheduledTask `
    -TaskName $taskName `
    -Action $action `
    -Trigger $trigger `
    -Settings $settings `
    -Description "Run the 24/7 Intraday News Sentiment Engine (single instance, auto-restart on crash)." `
    -Force | Out-Null

Write-Host "Registered '$taskName' ($runnerExe run.py --api --watchdog)"
Write-Host "  Trigger          : $(if ($AtBoot) { 'AtStartup' } else { 'AtLogOn' }) (+30s delay)"
Write-Host "  MultipleInstances: IgnoreNew (+ in-app OS singleton lock)"
Write-Host "  Restart policy   : RestartCount=999, RestartInterval=1m (+5s Python watchdog)"
