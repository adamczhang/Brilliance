# Kept for independent recovery layout and the legacy validation kit.
# Application settings are managed by engine/settings.py.
function Set-BrlProcessEnv([string]$Name, $Value) {
  if ($null -eq $Value -or "$Value" -eq '') { [Environment]::SetEnvironmentVariable($Name, [NullString]::Value, 'Process') }
  else { [Environment]::SetEnvironmentVariable($Name, [string]$Value, 'Process') }
}

function ConvertFrom-BrlPciLocation([string]$loc) {
  if ($loc -match '(?i)\bbus\b\D*?(\d+)') { return [int]$Matches[1] }
  return -1
}
function Get-BrlPciBus([string]$instanceId) {
  $n = (Get-PnpDeviceProperty -InstanceId $instanceId -KeyName DEVPKEY_Device_BusNumber -ErrorAction SilentlyContinue).Data
  if ($null -ne $n -and "$n" -match '^\d+$') { return [int]"$n" }
  return (ConvertFrom-BrlPciLocation "$((Get-PnpDeviceProperty -InstanceId $instanceId -KeyName DEVPKEY_Device_LocationInfo -ErrorAction SilentlyContinue).Data)")
}
