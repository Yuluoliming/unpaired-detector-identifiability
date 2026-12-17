# Launch the last untested combination: structured 3-number mean + trainable
# amplitude + the full 180-epoch schedule.
#
# WHY YOU WOULD RUN THIS. The mean-map problem this programme opened with is
# already answered - `Run_H_kneeStdSTRUCT2` showed a three-number structured table
# is indistinguishable from an absent mean map on the 1S peak (0.918 both) and on
# every conditional axis of the section-1.41 three-arm table, while the free
# 840k-parameter map is the only broken form (1.202 with an -81 MeV peak shift).
# So this arm is NOT needed to settle the mean map.
#
# What it settles is the attribution of the remaining ~9 % width gap. Every arm so
# far varies two things at once:
#
#   arm         mean map     amplitude             schedule
#   STRUCT2     structured   FROZEN                20 ep
#   MEANOFF     absent       FROZEN                20 ep
#   Std180      absent       trainable             180 ep
#   MeanOn      FREE         trainable             180 ep
#   THIS ARM    structured   trainable             180 ep
#
# so (this arm, MeanOn) isolates the mean map's FORM at a trainable amplitude, and
# (this arm, Std180) isolates the mean map's PRESENCE. The mean table is copied
# byte-for-byte from STRUCT2, so the mean map is held rather than re-derived.
#
# NO PREREQUISITE IS OUTSTANDING. `Run_H_kneeAmpMeanOn` and `Run_H_kneeAmpStd180`
# both completed 180 epochs, so the comparison table is already populated and this
# run only adds a row.
#
# USAGE
# -----
#   powershell -NoProfile -ExecutionPolicy Bypass -File C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_joint/launch_struct180.ps1
#
# Flags:
#   -Check      resolve the config, build the model, verify no checkpoint collides
#               and print the parameter report. Runs in about a minute and trains
#               nothing. Use this first if you want to be sure before committing
#               the budget.
#   -Smoke      one epoch per stage on a miniature model, then clean up. This does
#               NOT validate the full-size architecture - see the note in the
#               output - so it is a syntax check, not a safety check.
#   -Resume     continue a run that was interrupted, from its own checkpoints.
#   -DryRun     pass `--dry-run` through to run_joint, which resolves the config
#               and data and exits.
#
# The default action is the real 180-epoch run. It refuses to start if the run
# directory already holds training artifacts, so a second invocation cannot
# silently overwrite the first - pass -Resume for that case instead.
#
# DURATION: measured on this host with a single arm resident, about 4.5 hours.
# The GPU is an RTX 4080 Laptop with 12 GiB, and this run peaks near 3.2 GiB.
#
# WHEN IT FINISHES, the read is:
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_joint/postrun_plots.ps1 `
#       -Run Run_H_kneeAmpStruct180 -Labels best_model
#
#   python C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_joint/upsilon_component_response_test.py --device cuda --events 0
#
#   python C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_joint/amplitude_curve_compare.py --device cuda
#
# The first gives the standard 12-directory figure set, the second the 1S peak, and
# the third the amplitude-ladder rms residual - the diagnostic that needs no
# derivation. Reference values to compare against are listed in the config header.

param(
  [switch]$Check,
  [switch]$Smoke,
  [switch]$Resume,
  [switch]$DryRun,
  [string]$Device = 'cuda',
  # The `--run` id `run_joint` expects, NOT the config file name. The resolution
  # rule is `configs_joint/cms_Joint_<ID>.yaml`, matching `--run <ID>`:
  #   -Run H_kneeAmpStruct180  ->  C:/Users/AhrixMarin/Desktop/otus_program/configs/otus/configs_joint/cms_Joint_runH_kneeAmpStruct180.yaml
  [string]$Run = 'H_kneeAmpStruct180'
)

$ErrorActionPreference = 'Stop'
Set-Location (Join-Path $PSScriptRoot '..')
$py = 'C:\Users\AhrixMarin\.conda\envs\cms\python.exe'
if (-not (Test-Path $py)) { throw "python not found: $py" }

$yaml = "configs_joint/cms_Joint_run$Run.yaml"
if (-not (Test-Path $yaml)) { throw "config not found: $yaml" }
$runName = (Select-String -Path $yaml -Pattern '^run_name:\s*(\S+)' | Select-Object -First 1)
if (-not $runName) { throw "no run_name in $yaml" }
$dir = "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/$($runName.Matches[0].Groups[1].Value)"

Write-Host "[launch] config : $yaml"
Write-Host "[launch] run dir: $dir"

# --- the collision guard, so a second launch cannot silently clobber the first ---
if ((Test-Path $dir) -and (Test-Path "$dir/history.json") -and -not $Resume -and -not $Check) {
  throw "$dir already holds training artifacts. Use -Resume to continue it, or pick a new run name."
}

# --- config resolution and model construction, without training -----------------
Write-Host "[launch] resolving config and building the model (no training)"
& $py -c @"
import sys
from pathlib import Path
repo = Path(r'$($PWD.Path)')
for d in ('scripts', 'scripts_sota', 'scripts_joint', 'C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_joint/upsilon', 'C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts/paired'):
    sys.path.insert(0, str(repo / d))
from cms_data import load_config
from joint_data import resolve_joint_config, load_joint_regions
from joint_model import build_joint_autoencoder, apply_declared_strips

config = resolve_joint_config(load_config(Path(r'$yaml')))
model_config = config['model']
print('  run_label        :', config.get('run_label', '')[:70])
print('  hidden / steps   :', model_config.get('hidden_dims'), '/', model_config.get('flow_steps'))
print('  mean_mode        :', model_config.get('mean_mode', 'neural'))
print('  encoder mean_mode:', (model_config.get('encoder_noise_overrides') or {}).get('mean_mode', '<inherits>'))
print('  mean_eta_edges   :', model_config.get('mean_eta_edges'))
print('  amplitude mode   :', model_config.get('noise_amplitude_mode', '<unset>'))
print('  freeze amplitude :', model_config.get('freeze_noise_amplitude'))
enabled = [s['name'] for s in config['stages'] if s.get('enabled')]
total_epochs = sum(int(s.get('epochs', 0)) for s in config['stages'] if s.get('enabled'))
print('  stages enabled   :', len(enabled), 'totalling', total_epochs, 'epochs')
for stage in config['stages']:
    if stage.get('enabled'):
        print('      %-36s ep=%-4s core=%s tail=%s' % (
            stage['name'], stage.get('epochs'),
            stage.get('core_noise_multiplier'), stage.get('tail_noise_multiplier')))

arrays, _ci, _rc, _pi = load_joint_regions(config, num_samples=1000, use_cache=True)
model = build_joint_autoencoder(config['model'], arrays,
                                config.get('muon_mass', 0.1056583755),
                                config.get('daughter_masses'))
apply_declared_strips(model, config)
total = sum(p.numel() for p in model.parameters())
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
print('  parameters       : %d total, %d requires_grad' % (total, trainable))
table = 0
for step_index, step in enumerate(model.decoder.steps):
    entries = getattr(step, 'mean_table', None)
    if entries:
        table += sum(len(e) for e in entries if e)
print('  mean table entries: %d per decoder step (against 840k for a free map)' % (
    table // max(len(model.decoder.steps), 1)))
if not model.decoder.steps:
    raise SystemExit('the model has no decoder steps')
print('  OK')
"@
if ($LASTEXITCODE -ne 0) { throw "config resolution failed" }

if ($Check -or $DryRun) {
  Write-Host "[launch] -Check/-DryRun requested: not training."
  if ($DryRun) {
    & $py C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_joint/run_joint.py --run $Run --device $Device --dry-run
  }
  exit 0
}

if ($Smoke) {
  Write-Host "[launch] -Smoke: one epoch per stage on a MINIATURE model."
  Write-Host "[launch] NOTE: --smoke builds hidden_dims [64,64] with 1 flow step,"
  Write-Host "[launch]       about 12,964 parameters, NOT the real 830,536. It catches"
  Write-Host "[launch]       syntax and wiring errors only; it cannot validate the"
  Write-Host "[launch]       full-size architecture or the gradient path. Use -Check for"
  Write-Host "[launch]       the architecture report and mean_map_gradient_probe.py for"
  Write-Host "[launch]       the gradient path."
  & $py C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_joint/run_joint.py --run $Run --device $Device --smoke
  if ($LASTEXITCODE -ne 0) { throw "smoke run failed" }
  & $py C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_joint/clean_preflight.py --root outputs --apply
  Write-Host "[launch] smoke complete and preflight directories removed."
  exit 0
}

$resumeFlag = @()
if ($Resume) { $resumeFlag = @('--resume') }
New-Item -ItemType Directory -Force -Path logs | Out-Null
$log = "logs/$Run.log"
Write-Host "[launch] starting the real run; logging to $log"
Write-Host "[launch] this is about 4.5 hours. Interrupt with Ctrl-C; restart with -Resume."
& $py C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_joint/run_joint.py --run $Run --device $Device @resumeFlag 2>&1 |
  Tee-Object -FilePath $log
if ($LASTEXITCODE -ne 0) { throw "run failed; see $log" }

Write-Host "[launch] complete. Next reads:"
Write-Host "  powershell -NoProfile -ExecutionPolicy Bypass -File C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_joint/postrun_plots.ps1 -Run $($runName.Matches[0].Groups[1].Value)"
Write-Host "  $py C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_joint/upsilon_component_response_test.py --device cuda --events 0"
Write-Host "  $py C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_joint/amplitude_curve_compare.py --device cuda"
