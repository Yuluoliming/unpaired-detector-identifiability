<#
.SYNOPSIS
  Seed-replication launcher for Run_H_kneeAmpTrain (Q4 of the known-K programme).

.DESCRIPTION
  The 5-seed CMS replication specified in task-4 / C:/Users/AhrixMarin/Desktop/otus_program/docs/otus/docs/known_k_information_plan_2026-10-17.md
  section 3 Q4: five sequential 20-epoch stage-1 runs of Run_H_kneeAmpTrain, one per
  training seed (1..5), on the local RTX 4080, each followed by the memory-1.69
  component-resolved Upsilon 1S readout at that arm's stage-1 best checkpoint.

  What it does per seed:
    1. checks nvidia-smi (no long job may already be running) and records the reading;
    2. runs `conda run --no-capture-output -n cms python C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_joint/run_joint.py
       --run H_kneeAmpTrain_s<seed> --device cuda`, teeing to logs/seed_s<seed>_train.log
       and recording the exit code;
    3. runs the memory-1.69 readout
       (C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/bench_information/seed_robustness/seed_readout.py), which
       imports C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_joint/upsilon_component_response_test.py and
       C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_joint/kernel_amplitude_learned_figure.py unmodified;
    4. records peak torch CUDA memory from the run's own history.json
       (peak_cuda_allocated_gb / peak_cuda_reserved_gb).

  Every command, exit code, GPU reading and peak is appended to
  logs/launch_log.txt and logs/launch_log.jsonl. A failed run keeps its log and the
  loop continues with the next seed. A seed whose run directory already contains
  history.json is treated as complete and its training is skipped (it is still read
  out), so this script is the resume command: re-run it after an interruption.

  It never writes into an existing run directory or an existing config; the only
  directories it creates are C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_H_kneeAmpTrain_s1..s5/ (by the
  trainer) and C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/bench_information/seed_robustness/.

.EXAMPLE
  powershell -NoProfile -ExecutionPolicy Bypass -File C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_bench/seed_robustness.ps1
.EXAMPLE
  powershell -NoProfile -ExecutionPolicy Bypass -File C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_bench/seed_robustness.ps1 -Seeds 3,4,5
.EXAMPLE
  powershell -NoProfile -ExecutionPolicy Bypass -File C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_bench/seed_robustness.ps1 -SkipReadout
#>
param(
    [int[]]$Seeds = @(1, 2, 3, 4, 5),
    [string]$Device = 'cuda',
    [switch]$SkipReadout
)

$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo

$bench = Join-Path $repo 'C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs\cms_Joint\bench_information\seed_robustness'
$logs = Join-Path $bench 'logs'
$readout = Join-Path $bench 'seed_readout.py'
New-Item -ItemType Directory -Force -Path $logs | Out-Null
$launchLog = Join-Path $logs 'launch_log.txt'
$launchJsonl = Join-Path $logs 'launch_log.jsonl'

# Mirror run_joint.py's Windows OpenMP escape hatch, so a direct `python` call
# from this launcher behaves exactly like the training entry point does.
$env:KMP_DUPLICATE_LIB_OK = 'TRUE'
# Unbuffered stdout, so the per-epoch lines reach the Tee log while a run is
# still in progress (Python block-buffers when its stdout is a pipe).
$env:PYTHONUNBUFFERED = '1'

function Write-LaunchLog {
    param([string]$Message)
    $line = "$(Get-Date -Format 'yyyy-MM-ddTHH:mm:ssK') $Message"
    Add-Content -Path $launchLog -Value $line
    Write-Host $line
}

function Write-LaunchRecord {
    param([hashtable]$Record)
    $Record['time'] = (Get-Date -Format 'yyyy-MM-ddTHH:mm:ssK')
    ($Record | ConvertTo-Json -Compress) | Add-Content -Path $launchJsonl
}

function Get-GpuReading {
    $raw = (& nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits) -join ' '
    return $raw.Trim()
}

Write-LaunchLog "seed replication launcher start; seeds=$($Seeds -join ','); device=$Device"
Write-LaunchLog "readout driver: $readout"
Write-LaunchLog "readout convention: memory 1.69 (stage-1 best, whole-prior decode, 1S selected after decode, continuum-reweighted prior, fitted peak / CMS 84.42 MeV)"

if (-not $SkipReadout -and -not (Test-Path $readout)) {
    throw "readout driver not found: $readout"
}

foreach ($seed in $Seeds) {
    $runId = "H_kneeAmpTrain_s$seed"
    $runName = "Run_H_kneeAmpTrain_s$seed"
    $runDir = Join-Path $repo "C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs\cms_Joint\$runName"
    $trainLog = Join-Path $logs "seed_s${seed}_train.log"
    $readoutLog = Join-Path $logs "seed_s${seed}_readout.log"

    Write-LaunchLog "=== seed $seed ($runId) ==="
    $gpu = Get-GpuReading
    Write-LaunchLog "nvidia-smi before seed ${seed}: $gpu"
    $usedMiB = [int](($gpu -split ',')[0].Trim())
    if ($usedMiB -gt 4000) {
        Write-LaunchLog "ABORT: GPU already has ${usedMiB} MiB used before seed $seed - another long job is running. Free it and re-run this script (completed seeds are skipped)."
        Write-LaunchRecord @{ seed = $seed; step = 'gpu_check'; status = 'abort'; gpu = $gpu }
        exit 2
    }

    $trainingComplete = Test-Path (Join-Path $runDir 'history.json')
    if ($trainingComplete) {
        Write-LaunchLog "seed ${seed}: run directory already has history.json - skipping training (resume mode; new run directories only, never overwritten)"
        Write-LaunchRecord @{ seed = $seed; step = 'train'; status = 'skipped_existing'; run_dir = $runDir }
    } else {
        if (Test-Path $runDir) {
            Write-LaunchLog "seed ${seed}: WARNING run directory exists without history.json; the trainer may refuse to overwrite it. Check $runDir"
        }
        $trainCommand = "conda run --no-capture-output -n cms python C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_joint/run_joint.py --run $runId --device $Device"
        Write-LaunchLog "seed ${seed}: TRAIN  $trainCommand   (log: $trainLog)"
        $started = Get-Date
        & conda run --no-capture-output -n cms python C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_joint/run_joint.py --run $runId --device $Device *>&1 |
            Tee-Object -FilePath $trainLog
        $code = $LASTEXITCODE
        $elapsed = ((Get-Date) - $started).TotalMinutes
        Write-LaunchLog "seed ${seed}: TRAIN exit code $code after $([math]::Round($elapsed, 1)) min"
        Write-LaunchRecord @{ seed = $seed; step = 'train'; status = 'ran'; command = $trainCommand; exit_code = $code; elapsed_min = [math]::Round($elapsed, 1); log = $trainLog }
        if ($code -ne 0) {
            Write-LaunchLog "seed ${seed}: training FAILED (exit $code); log kept at $trainLog; continuing with the next seed"
            Write-LaunchRecord @{ seed = $seed; step = 'train'; status = 'failed'; exit_code = $code }
            continue
        }
    }

    $historyPath = Join-Path $runDir 'history.json'
    if (Test-Path $historyPath) {
        try {
            $history = Get-Content $historyPath -Raw | ConvertFrom-Json
            $peakAlloc = [math]::Round((($history | Measure-Object -Property peak_cuda_allocated_gb -Maximum).Maximum), 3)
            $peakReserved = [math]::Round((($history | Measure-Object -Property peak_cuda_reserved_gb -Maximum).Maximum), 3)
            $lastEpoch = $history[-1]
            Write-LaunchLog "seed ${seed}: peak torch CUDA memory allocated $peakAlloc GiB / reserved $peakReserved GiB; last global_epoch $($lastEpoch.global_epoch)"
            Write-LaunchRecord @{ seed = $seed; step = 'gpu_peak'; peak_allocated_gb = $peakAlloc; peak_reserved_gb = $peakReserved; last_global_epoch = $lastEpoch.global_epoch }
        } catch {
            Write-LaunchLog "seed ${seed}: could not read peak CUDA memory from ${historyPath}: $_"
        }
    }

    if (-not $SkipReadout) {
        $readoutCommand = "conda run --no-capture-output -n cms python $readout --device $Device --run $runName --output-dir $bench"
        Write-LaunchLog "seed ${seed}: READOUT  $readoutCommand   (log: $readoutLog)"
        & conda run --no-capture-output -n cms python $readout --device $Device --run $runName --output-dir $bench *>&1 |
            Tee-Object -FilePath $readoutLog
        $readCode = $LASTEXITCODE
        Write-LaunchLog "seed ${seed}: READOUT exit code $readCode"
        Write-LaunchRecord @{ seed = $seed; step = 'readout'; status = 'ran'; command = $readoutCommand; exit_code = $readCode; log = $readoutLog }
    }
}

Write-LaunchLog "seed replication launcher done"
