<#
.SYNOPSIS
    Configures Windows 11 power settings for SAM closed-lid operation (HP Victus).
.DESCRIPTION
    When plugged in (AC), sets "Closing the lid" to "Do nothing" (0) and disables
    AC sleep timeout so SAM Desktop and Ollama remain operational with the lid closed.
    Does not alter battery (DC) lid-close behavior unless -IncludeBattery is specified,
    preventing overheating inside a backpack.
.PARAMETER Verify
    Only inspect and print current power settings without modifying anything.
.PARAMETER IncludeBattery
    Also set DC (on-battery) lid action to Do Nothing (not recommended for travel).
#>
param(
    [switch]$Verify,
    [switch]$IncludeBattery
)

$ErrorActionPreference = "Stop"

# Standard Windows power GUIDs
$SUB_BUTTONS = "4f971e89-eebd-4455-a8de-9e59040e7347"
$LIDACTION   = "5ca83367-6e45-459f-a27b-476b1d01c936"

Write-Host "=== Windows Power Configuration for SAM Background Runtime ===" -ForegroundColor Cyan

if ($Verify) {
    Write-Host "`nCurrent Active Power Scheme:"
    powercfg /GETACTIVESCHEME
    Write-Host "`nLid Close Action (0=Do Nothing, 1=Sleep, 2=Hibernate, 3=Shut Down):"
    powercfg /QUERY SCHEME_CURRENT $SUB_BUTTONS $LIDACTION
    exit 0
}

Write-Host "Setting AC (plugged-in) lid close action -> Do Nothing (0)..."
powercfg /SETACVALUEINDEX SCHEME_CURRENT $SUB_BUTTONS $LIDACTION 0

Write-Host "Disabling AC sleep & hibernate timeouts..."
powercfg /CHANGE standby-timeout-ac 0
powercfg /CHANGE hibernate-timeout-ac 0

if ($IncludeBattery) {
    Write-Warning "Setting DC (battery) lid close action -> Do Nothing (0). Ensure laptop has airflow!"
    powercfg /SETDCVALUEINDEX SCHEME_CURRENT $SUB_BUTTONS $LIDACTION 0
}

# Apply the updated scheme
powercfg /SETACTIVE SCHEME_CURRENT

Write-Host "`nApplied. Verifying settings:" -ForegroundColor Green
powercfg /QUERY SCHEME_CURRENT $SUB_BUTTONS $LIDACTION
