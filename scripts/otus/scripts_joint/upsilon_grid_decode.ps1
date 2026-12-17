# Decode the Upsilon prior with the four grid arms on a FIXED checkpoint rule each.
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_joint/upsilon_grid_decode.ps1
#
# Why a fixed rule: the four arms' best_model.pt were selected at different stages
# (kneeStd ep55 stage2, kneeStdA ep165 stage3, kneeStdTail10 ep35 stage2,
# kneeStdTail00 ep165 stage3), so they are not comparable across arms - see the note
# in upsilon_transfer_test.py. We decode stage-1 best (the deterministic warmup, the
# checkpoint the in-domain readout uses) and last_model.pt (ep 180) for every arm.
# Read-only w.r.t. existing artifacts; writes only into <run>/upsilon_grid/ and logs/.
$ErrorActionPreference = 'Continue'
Set-Location (Join-Path $PSScriptRoot '..')
$py = 'C:\Users\AhrixMarin\.conda\envs\cms\python.exe'
$prior = 'D:/otus_program_data/otus/data/upsilon_prior_continuumReweighted.hdf5'

foreach ($arm in 'H_kneeStd', 'H_kneeStdA', 'H_kneeStdTail10', 'H_kneeStdTail00') {
  $run = "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_$arm"
  $out = "$run/upsilon_grid"
  New-Item -ItemType Directory -Force -Path $out | Out-Null
  $stage1 = (Get-ChildItem "$run/best_*stage1*.pt" | Select-Object -First 1).FullName
  $pairs = @(@('stage1best', $stage1), @('last', (Resolve-Path "$run/last_model.pt").Path))
  foreach ($pair in $pairs) {
    $label = $pair[0]
    Write-Host "=== $arm $label $(Get-Date -Format 'HH:mm:ss')"
    & $py C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_joint/upsilon/decode_prior.py --run-dir $run --checkpoint $pair[1] `
      --prior $prior --output "$out/$($label)_xspace.hdf5" --device cuda *> "logs/upsilon_$arm.$label.log"
    Write-Host "=== $arm $label exit=$LASTEXITCODE"
  }
}
Write-Host "=== decode grid done $(Get-Date -Format 'HH:mm:ss')"
