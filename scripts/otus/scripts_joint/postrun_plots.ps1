# Produce the standard post-training plot set for one cms_Joint run.
#
#   pwsh -NoProfile -File C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_joint/postrun_plots.ps1 -Run Run_H_kneeStdLEARNED3
#   pwsh -NoProfile -File C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_joint/postrun_plots.ps1 -Run <ID> -SkipTransfer   # fast subset
#
# This reproduces the A2frozen-style layout, which is what the project reads:
#
#   <run>/paperstyle_<label>/                      plot_joint_paperstyle.py
#   <run>/noise_budget/                            fixed_z_noise_budget.py
#   <run>/upsilon_peak_medians/                    upsilon_peak_medians.py
#   <run>/slice_diagnostic_native_<label>/         slice_resolved_diagnostic.py (native noise)
#   <run>/upsilon_transfer_<label>/                upsilon_transfer_test.py  (CKKWL 0j+1j prior)
#   <run>/upsilon_transfer_continuumReweighted_<label>/   same, continuum-reweighted prior
#   <run>/upsilon_transfer_comparison/             upsilon_transfer_comparison.py
#   <run>/upsilon_transfer_continuumReweighted_comparison/ same for the other prior
#
# plus the mean-map-line diagnostics that live outside the run dir:
#
#   C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/upsilon_component_response/  upsilon_component_response_test.py
#   C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/mean_map_three_arm/          mean_map_three_arm_comparison.py
#
# Read-only with respect to checkpoints and data: it only writes new analysis
# directories and logs/. Re-running is safe; use -Overwrite to redo decodes.
#
# Checkpoint labels default to `best_model` and `last_model`. Every arm should be
# scored on the SAME rule; the programme's primary rule is the stage-1 best
# (`best_<run>_stage1_*.pt`), so pass `-Labels stage1best,last_model` for an
# apples-to-apples comparison across arms.
param(
  [Parameter(Mandatory = $true)][string]$Run,
  # Comma-separated. A single string rather than string[] because `-File` cannot
  # pass PowerShell array syntax from a shell command line.
  [string]$Labels = 'best_model,last_model',
  [switch]$SkipTransfer,
  [switch]$SkipPaperstyle,
  [switch]$SkipBudget,
  [switch]$SkipPeakMedians,
  [switch]$SkipSlice,
  [switch]$SkipComparison,
  [switch]$Overwrite,
  [string]$Device = 'cuda'
)

$labelList = $Labels -split ',' | Where-Object { $_ -ne '' } | ForEach-Object { $_.Trim() }

$ErrorActionPreference = 'Continue'
Set-Location (Join-Path $PSScriptRoot '..')
$py = 'C:\Users\AhrixMarin\.conda\envs\cms\python.exe'
if (-not (Test-Path $py)) { throw "python not found: $py" }
$runDir = "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/$Run"
if (-not (Test-Path $runDir)) { throw "run dir not found: $runDir" }
New-Item -ItemType Directory -Force -Path logs | Out-Null
$overwriteFlag = @(); if ($Overwrite) { $overwriteFlag = @('--overwrite') }

# Resolve the checkpoint files for the requested labels.
$checkpoints = @()
foreach ($label in $labelList) {
  $path = $null
  if ($label -eq 'best_model') { $path = "$runDir/best_model.pt" }
  elseif ($label -eq 'last_model') { $path = "$runDir/last_model.pt" }
  elseif ($label -eq 'stage1best') {
    $hit = Get-ChildItem "$runDir/best_*stage1*.pt" -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($hit) { $path = $hit.FullName }
  }
  else { $path = "$runDir/$label.pt" }
  if ($path -and (Test-Path $path)) {
    $checkpoints += [pscustomobject]@{ Label = $label; Path = (Resolve-Path $path).Path }
  } else {
    Write-Host "[postrun] skip label '$label': no checkpoint at $path"
  }
}
if ($checkpoints.Count -eq 0) { throw "no checkpoints found in $runDir for labels $($Labels -join ',')" }
Write-Host "[postrun] $Run : $($checkpoints.Count) checkpoint(s): $(($checkpoints | ForEach-Object { $_.Label }) -join ', ')"

function Invoke-Step([string]$name, [scriptblock]$body) {
  Write-Host "[postrun] === $name  $(Get-Date -Format 'HH:mm:ss')"
  & $body
  Write-Host "[postrun] === $name exit=$LASTEXITCODE"
}

# ---------------------------------------------------------------- per-checkpoint
foreach ($ck in $checkpoints) {
  $rel = Resolve-Path -Relative $ck.Path
  $rel = $rel -replace '^\.\\', '' -replace '\\', '/'
  $tag = $ck.Label

  if (-not $SkipPaperstyle) {
    $out = "$runDir/paperstyle_$tag"
    # plot_joint_paperstyle needs a config. `config.resolved.json` is the fully
    # resolved one the run itself wrote (configs_joint/*.yaml are inheritance
    # chains, so the top-level file alone is not enough here).
    $cfgPath = "$runDir/config.resolved.json"
    if (-not (Test-Path $cfgPath)) {
      if (Test-Path "$runDir/provenance.json") {
        try {
          $prov = Get-Content "$runDir/provenance.json" -Raw | ConvertFrom-Json
          if ($prov.config_path) { $cfgPath = $prov.config_path }
        } catch { }
      }
    }
    Invoke-Step "paperstyle_$tag" {
      & $py C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_joint/plot_joint_paperstyle.py --config $cfgPath --checkpoint $ck.Path `
        --output-dir $out --device $Device *> "logs/postrun_$($Run).paperstyle_$tag.log"
    }
  }

  if (-not $SkipBudget) {
    Invoke-Step "noise_budget($tag)" {
      & $py C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_joint/fixed_z_noise_budget.py --checkpoint "$tag=$rel" `
        --output-dir "$runDir/noise_budget" --device $Device --skip-sha256 `
        *> "logs/postrun_$($Run).noise_budget_$tag.log"
    }
  }

  if (-not $SkipPeakMedians) {
    Invoke-Step "upsilon_peak_medians($tag)" {
      & $py C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_joint/upsilon_peak_medians.py --checkpoint "$tag=$rel" `
        --output-dir "$runDir/upsilon_peak_medians" --device $Device `
        *> "logs/postrun_$($Run).peak_medians_$tag.log"
    }
  }

  if (-not $SkipSlice) {
    $out = "$runDir/slice_diagnostic_native_$tag"
    Invoke-Step "slice_diagnostic_native_$tag" {
      & $py C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_joint/slice_resolved_diagnostic.py --checkpoint $ck.Path --output-dir $out `
        *> "logs/postrun_$($Run).slice_native_$tag.log"
    }
  }

  if (-not $SkipTransfer) {
    foreach ($prior in @(
        @{ Tag = '';                          File = 'D:/otus_program_data/otus/data/cms_upsilon_mumu_mg5py8_ckkwl_8tev_inclusive_0j1j_fiducial_8p5_11p5_1M.hdf5' },
        @{ Tag = 'continuumReweighted_';      File = 'D:/otus_program_data/otus/data/upsilon_prior_continuumReweighted.hdf5' })) {
      $out = "$runDir/upsilon_transfer_$($prior.Tag)$tag"
      Invoke-Step "upsilon_transfer_$($prior.Tag)$tag" {
        & $py C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_joint/upsilon_transfer_test.py --run-dir $runDir --checkpoint $ck.Path `
          --prior $prior.File --output-dir $out --device $Device @overwriteFlag `
          *> "logs/postrun_$($Run).transfer_$($prior.Tag)$tag.log"
      }
    }
  }
}

# ------------------------------------------------------------------- run-level
if (-not $SkipComparison) {
  foreach ($prior in @(
      @{ Tag = '';                     File = 'D:/otus_program_data/otus/data/cms_upsilon_mumu_mg5py8_ckkwl_8tev_inclusive_0j1j_fiducial_8p5_11p5_1M.hdf5';
         Out = "$runDir/upsilon_transfer_comparison" },
      @{ Tag = 'continuumReweighted_'; File = 'D:/otus_program_data/otus/data/upsilon_prior_continuumReweighted.hdf5';
         Out = "$runDir/upsilon_transfer_continuumReweighted_comparison" })) {
    $samples = @()
    foreach ($ck in $checkpoints) {
      $dir = "$runDir/upsilon_transfer_$($prior.Tag)$($ck.Label)"
      if (Test-Path "$dir/quantitative_z_to_x") {
        $samples += @('--sample', "$($ck.Label)=$((Resolve-Path $dir).Path)")
      }
    }
    if ($samples.Count -gt 0) {
      Invoke-Step "transfer_comparison$($prior.Tag)" {
        & $py C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_joint/upsilon_transfer_comparison.py --run-dir $runDir `
          --prior $prior.File --output-dir $prior.Out @samples --title "$Run : $($prior.Tag)prior" `
          *> "logs/postrun_$($Run).transfer_comparison_$($prior.Tag).log"
      }
    } else {
      Write-Host "[postrun] skip transfer comparison $($prior.Tag): no transfer dirs"
    }
  }
}

# --------------------------------------------------- the mean-map line diagnostics
Invoke-Step 'kernel_width_gap' {
  & $py C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_joint/kernel_width_gap_figure.py --device $Device `
    *> "logs/postrun_$($Run).kernel_width_gap.log"
}
Invoke-Step 'upsilon_component_response' {
  & $py C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_joint/upsilon_component_response_test.py --device $Device --events 0 `
    *> "logs/postrun_$($Run).component_response.log"
}
Invoke-Step 'mean_map_three_arm' {
  & $py C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_joint/mean_map_three_arm_comparison.py --device $Device --draws 8 --upsilon-events 20000 `
    *> "logs/postrun_$($Run).three_arm.log"
}

Write-Host "[postrun] $Run complete  $(Get-Date -Format 'HH:mm:ss')"
Write-Host "[postrun] layout:"
Get-ChildItem $runDir -Directory | ForEach-Object {
  $n = (Get-ChildItem $_.FullName -Recurse -File).Count
  Write-Host ("  {0,-58} {1,4} files" -f $_.Name, $n)
}
