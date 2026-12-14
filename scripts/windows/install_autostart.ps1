<#
.SYNOPSIS
    Installs or removes Windows Task Scheduler auto-start tasks for SAM.
.DESCRIPTION
    Registers two tasks under the current user:
      1. SAM-Background-Runtime: runs runtime/background/supervisor.py at logon
         with automatic restart on failure.
      2. SAM-Session-Agent: runs runtime/session_agent/agent.py in the
         interactive user session for desktop awareness & GUI automation.
.PARAMETER Uninstall
    Removes the scheduled tasks instead of registering them.
.PARAMETER SamRoot
    Path to the SAM repository root (defaults to two levels above this script).
#>
param(
    [switch]$Uninstall,
    [string]$SamRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
)

$ErrorActionPreference = "Stop"

$RuntimeTaskName = "SAM-Background-Runtime"
$AgentTaskName   = "SAM-Session-Agent"

if ($Uninstall) {
    foreach ($name in @($RuntimeTaskName, $AgentTaskName)) {
        if (Get-ScheduledTask -TaskName $name -ErrorAction SilentlyContinue) {
            Unregister-ScheduledTask -TaskName $name -Confirm:$false
            Write-Host "Removed scheduled task: $name" -ForegroundColor Yellow
        } else {
            Write-Host "Scheduled task not found: $name"
        }
    }
    exit 0
}

$PythonExe = (Get-Command python -ErrorAction Stop).Source
$UserId = [System.Security.Principal.WindowsIdentity]::GetCurrent().Name

# 1. Background Runtime Supervisor
$RuntimeAction = New-ScheduledTaskAction `
    -Execute $PythonExe `
    -Argument "-m runtime.background.supervisor" `
    -WorkingDirectory $SamRoot

$RuntimeTrigger = New-ScheduledTaskTrigger -AtLogOn -User $UserId
$RuntimeSettings = New-ScheduledTaskSettingsSet `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries `
    -StartWhenAvailable `
    -RestartCount 5 `
    -RestartInterval (New-TimeSpan -Minutes 1) `
    -ExecutionTimeLimit (New-TimeSpan -Days 0)

Register-ScheduledTask `
    -TaskName $RuntimeTaskName `
    -Action $RuntimeAction `
    -Trigger $RuntimeTrigger `
    -Settings $RuntimeSettings `
    -Description "SAM Persistent Background Runtime Supervisor (crash recovery + Ollama check)" `
    -Force | Out-Null

Write-Host "Registered scheduled task: $RuntimeTaskName" -ForegroundColor Green

# 2. Interactive User Session Agent
$AgentAction = New-ScheduledTaskAction `
    -Execute $PythonExe `
    -Argument "-m runtime.session_agent.agent" `
    -WorkingDirectory $SamRoot

$AgentTrigger = New-ScheduledTaskTrigger -AtLogOn -User $UserId
$AgentSettings = New-ScheduledTaskSettingsSet `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries `
    -StartWhenAvailable `
    -RestartCount 5 `
    -RestartInterval (New-TimeSpan -Minutes 1) `
    -ExecutionTimeLimit (New-TimeSpan -Days 0)

Register-ScheduledTask `
    -TaskName $AgentTaskName `
    -Action $AgentAction `
    -Trigger $AgentTrigger `
    -Settings $AgentSettings `
    -Description "SAM Interactive User Session Agent (desktop observation & GUI automation)" `
    -Force | Out-Null

Write-Host "Registered scheduled task: $AgentTaskName" -ForegroundColor Green
Write-Host "`nYou can start them immediately with:"
Write-Host "  Start-ScheduledTask -TaskName $RuntimeTaskName"
Write-Host "  Start-ScheduledTask -TaskName $AgentTaskName"
