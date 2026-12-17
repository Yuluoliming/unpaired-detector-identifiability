# Sequential local runner for the std-denominator grid (memory.md Session 80).
#
#   pwsh C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_joint/run_grid_local.ps1                 # all four arms, in order
#   pwsh C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_joint/run_grid_local.ps1 H_kneeStd       # any subset, in the given order
#
# Why sequential here, unlike C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_joint/run_grid.sh (HPC3, four arms in parallel):
# the RTX 4080 Laptop has 12 GiB and a per-process torch cap of 11 GiB, so four
# 3.27 GiB arms do not fit at once, and the user asked for the arms in order.
# One arm = 180 epochs, ~4.6-5 h; per-arm logs go to logs/<arm>.local.log.
$ErrorActionPreference = 'Continue'
Set-Location (Join-Path $PSScriptRoot '..')
$py = 'C:\Users\AhrixMarin\.conda\envs\cms\python.exe'

$arms = if ($args.Count -gt 0) { $args } else { @('H_kneeStd', 'H_kneeStdA', 'H_kneeStdTail10', 'H_kneeStdTail00') }
New-Item -ItemType Directory -Force -Path logs | Out-Null

# Fail fast if an arm's output directory already exists (never clobber a run).
foreach ($arm in $arms) {
  $runName = "Run_$arm"
  if (Test-Path "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/$runName") { Write-Host "ABORT: C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/$runName already exists"; exit 2 }
}

$failed = @()
foreach ($arm in $arms) {
  $log = "logs/$arm.local.log"
  Write-Host "===== $arm start $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') -> $log"
  & $py C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_joint/run_joint.py --run $arm --device cuda *> $log
  $code = $LASTEXITCODE
  if ($code -eq 0) { Write-Host "===== $arm OK $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')" }
  else { Write-Host "===== $arm FAIL exit=$code $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') - see $log"; $failed += $arm }
}

Write-Host "===== grid done $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') failures: $($failed -join ',')"
Write-Host "readouts:"
foreach ($arm in $arms) {
  Write-Host "  $py C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_joint/response_scorecard.py --run-dir C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_$arm --all-checkpoints --device cuda"
}
exit ([int]($failed.Count -gt 0))
