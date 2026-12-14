# Run this script from an elevated PowerShell window.
# It permits only Tailscale IPv4 traffic to SAM's WebSocket port.
$ErrorActionPreference = 'Stop'
$ruleName = 'SAM WebSocket - Tailscale'
$existing = Get-NetFirewallRule -DisplayName $ruleName -ErrorAction SilentlyContinue
if ($existing) {
    Remove-NetFirewallRule -DisplayName $ruleName
    Write-Host "Replaced existing $ruleName"
}
New-NetFirewallRule `
    -DisplayName $ruleName `
    -Direction Inbound `
    -Action Allow `
    -Enabled True `
    -Profile Any `
    -Protocol TCP `
    -LocalPort 8899 `
    -RemoteAddress '100.64.0.0/10' | Out-Null
Write-Host "Created $ruleName"
Get-NetFirewallRule -DisplayName $ruleName | Get-NetFirewallPortFilter | Format-List Protocol,LocalPort
Get-NetFirewallRule -DisplayName $ruleName | Get-NetFirewallAddressFilter | Format-List RemoteAddress
