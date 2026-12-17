
$stage = "C:\Users\AhrixMarin\Desktop\otus_program\probes\dimuon_anchor\tmp_perf_bench\perf_stage"
$out   = "C:\Users\AhrixMarin\Desktop\otus_program\probes\dimuon_anchor\tmp_perf_bench\perf_out"
$python = "C:\Users\AhrixMarin\AppData\Local\Programs\Python\Python310\python.exe"
$env:DIMUON_ANCHOR_REPO = $stage
$env:DIMUON_ANCHOR_DATA = "D:\otus_program_data\dimuon_anchor"
$env:DIMUON_ANCHOR_OUT  = $out
$env:PYTHONPATH = "$stage\src"
$log = "C:\Users\AhrixMarin\Desktop\otus_program\probes\dimuon_anchor\tmp_perf_bench\perf_train_stdout.txt"
$errlog = "C:\Users\AhrixMarin\Desktop\otus_program\probes\dimuon_anchor\tmp_perf_bench\perf_train_stderr.txt"
if (Test-Path $log) { Remove-Item $log }
if (Test-Path $errlog) { Remove-Item $errlog }
$base = @(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) | ForEach-Object { [int]$_.Trim() }
$baseline = ($base | Measure-Object -Minimum).Minimum
Write-Output ("baseline_gpu_MiB=" + $baseline)
$sw = [System.Diagnostics.Stopwatch]::StartNew()
$p = Start-Process -FilePath $python -ArgumentList @("$stage\scripts\03_train.py","--data-dir","D:\otus_program_data\dimuon_anchor","--out-dir","$out","--tag","perf700") -PassThru -NoNewWindow -RedirectStandardOutput $log -RedirectStandardError $errlog
$peakGpu = 0; $peakCpu = 0; $utilPeak = 0; $n = 0
while (-not $p.HasExited) {
  $line = & nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits 2>$null
  if ($line) {
    $vals = ("$line" -split ",")
    $mem = [int]$vals[0].Trim(); $u = [int]$vals[1].Trim()
    if ($mem -gt $peakGpu) { $peakGpu = $mem }
    if ($u -gt $utilPeak) { $utilPeak = $u }
  }
  $proc = Get-Process -Id $p.Id -ErrorAction SilentlyContinue
  if ($proc) { $ws = [int]($proc.PeakWorkingSet64 / 1MB); if ($ws -gt $peakCpu) { $peakCpu = $ws } }
  Start-Sleep -Milliseconds 200
  $n++
}
$p.WaitForExit()
$sw.Stop()
Write-Output ("EXIT=" + $p.ExitCode + " WALL_S=" + [math]::Round($sw.Elapsed.TotalSeconds,2) + " samples=" + $n)
Write-Output ("peak_gpu_total_MiB=" + $peakGpu + " delta_MiB=" + ($peakGpu - $baseline) + " peak_cpu_MB=" + $peakCpu + " gpu_util_peak_pct=" + $utilPeak)
Write-Output "=== stdout ==="
Get-Content $log -ErrorAction SilentlyContinue
Write-Output "=== stderr ==="
Get-Content $errlog -ErrorAction SilentlyContinue
