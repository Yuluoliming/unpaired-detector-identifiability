# Pre-declared readout for the std-denominator grid (memory.md Session 80), run per arm
# as that arm's training finishes. Read-only w.r.t. training artifacts; every new file
# goes to logs/readout_<arm>.* and C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/{scorecard,d3b_readout_probe}/<run>.
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_joint/readout_grid_local.ps1
#
# Per arm: (1) response_scorecard.py --all-checkpoints  -> Axis R (within-z robust/std pair,
#          noise share) and Axis C (per-slice mass W1/floor, zero + native noise);
#          (2) identity_baseline.py                       -> identity / floor / vs_identity;
#          (3) d3b_readout_probe.py on stage1/2/3 best and last -> the physics readout
#              (native decoded J/psi mass std, zero-noise mean-map spread, kernel-only std).
# The std estimator is the whole point of this grid, so every summary line is a std.
$ErrorActionPreference = 'Continue'
Set-Location (Join-Path $PSScriptRoot '..')
$py = 'C:\Users\AhrixMarin\.conda\envs\cms\python.exe'
$arms = @('H_kneeStd', 'H_kneeStdA', 'H_kneeStdTail10', 'H_kneeStdTail00')
New-Item -ItemType Directory -Force -Path logs | Out-Null

foreach ($arm in $arms) {
  $run = "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_$arm"
  $eval = "$run/joint_evaluation.json"
  $t0 = Get-Date
  while (-not (Test-Path $eval)) {
    if (((Get-Date) - $t0).TotalHours -gt 8) { Write-Host "TIMEOUT $arm - no joint_evaluation.json"; break }
    Start-Sleep -Seconds 120
  }
  if (-not (Test-Path "$run/last_model.pt")) { Write-Host "SKIP $arm - no checkpoint"; continue }
  Write-Host "=== readout $arm start $(Get-Date -Format 'HH:mm:ss')"

  & $py C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_joint/response_scorecard.py --run-dir $run --all-checkpoints --device cuda --quiet *> "logs/readout_$arm.scorecard.log"
  & $py C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_joint/identity_baseline.py --run-dir $run *> "logs/readout_$arm.identity.log"

  $ckArgs = @()
  foreach ($stage in 'stage1', 'stage2', 'stage3') {
    $f = Get-ChildItem "$run/best_*_$stage*.pt" -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($f) { $ckArgs += '--checkpoint'; $ckArgs += "$($stage)best=$run/$($f.Name)" }
  }
  $last = Get-ChildItem "$run/last_*stage3*.pt" -ErrorAction SilentlyContinue | Select-Object -First 1
  if ($last) { $ckArgs += '--checkpoint'; $ckArgs += "last=$run/$($last.Name)" }
  & $py C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_joint/d3b_readout_probe.py @ckArgs --region jpsi --device cuda --output-dir "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/d3b_readout_probe/$arm" *> "logs/readout_$arm.d3b.log"
  Write-Host "=== readout $arm done $(Get-Date -Format 'HH:mm:ss')"
}

# Compact summary: Axis R + Axis C gate line, identity ratio, probe stds.
foreach ($arm in $arms) {
  $run = "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_$arm"
  if (-not (Test-Path "$run/joint_evaluation.json")) { continue }
  Write-Host "--- $arm"
  $sc = "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/scorecard/Run_$arm/SCORECARD.md"
  if (Test-Path $sc) { (Select-String -Path $sc -Pattern 'Gate|gate' | Select-Object -First 1).Line }
  $id = "logs/readout_$arm.identity.log"
  if (Test-Path $id) { (Select-String -Path $id -Pattern 'residual_rms_vs_identity' | Select-Object -First 2).Line }
  $probe = "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/d3b_readout_probe/$arm/d3b_readout.json"
  if (Test-Path $probe) {
    & $py -c "import json,sys;d=json.load(open(sys.argv[1]));print('cms_std=%.5f req_std=%.5f'%(d['reference']['cms_mass_std_gev'],d['reference']['required_quadrature_std_gev']));[print('  %-12s native_std=%.5f zero_noise_std=%.5f kernel_only=%.5f within_std=%.5f'%(k,v['native_noise']['ensemble_std_gev'],v['zero_noise']['ensemble_std_gev'],v['kernel_only_std_gev'],v['native_noise']['within_std_median_gev'])) for k,v in d['checkpoints'].items()]" $probe
  }
}
Write-Host "=== readout suite finished $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
