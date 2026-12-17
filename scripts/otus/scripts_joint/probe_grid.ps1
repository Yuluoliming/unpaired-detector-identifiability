# Progress probe for the local std-denominator grid (condition-based, one compact line).
#
#   ... -File C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_joint/probe_grid.ps1 -Target 130 -TimeoutSec 570   # until newest arm >= ep 130
#   ... -File C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_joint/probe_grid.ps1 -After H_kneeStd             # until a NEWER arm is writing
# Waits until the condition holds or -TimeoutSec elapses; prints the newest arm's state.
param([string]$Arm = '', [int]$Target = 0, [string]$After = '', [int]$TimeoutSec = 560)
Set-Location (Join-Path $PSScriptRoot '..')
$deadline = (Get-Date).AddSeconds($TimeoutSec)
function CurrentLog {
  Get-ChildItem logs/*.local.log -ErrorAction SilentlyContinue |
    Sort-Object LastWriteTime -Descending | Select-Object -First 1
}
function EpochCount($path) { (Select-String -Path $path -Pattern 'stage\d' -AllMatches | Measure-Object).Count }
function Name($f) { $f.BaseName -replace '\.local$', '' }
while ((Get-Date) -lt $deadline) {
  $f = CurrentLog
  if (-not $f) { Start-Sleep -Seconds 20; continue }
  $b = Name $f
  if ($After -and $b -ne $After) { break }
  if ($Arm -and $b -eq $Arm -and $Target -gt 0 -and (EpochCount $f.FullName) -ge $Target) { break }
  Start-Sleep -Seconds 20
}
$f = CurrentLog
if (-not $f) { "now $(Get-Date -Format 'HH:mm') no arm log"; exit 0 }
"now $(Get-Date -Format 'HH:mm') $(Name $f) $((EpochCount $f.FullName))/180 :: $((Get-Content $f.FullName -Tail 1))"
