$ErrorActionPreference = "Stop"
$out = "C:\Users\AhrixMarin\Desktop\otus_program\probes\dimuon_anchor\tmp_perf_bench\perf_out_rss"
New-Item -ItemType Directory -Force -Path (Join-Path $out "anchoring") | Out-Null
Copy-Item ("C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results\anchoring\summary.json") (Join-Path $out "anchoring\summary.json") -Force
$env:DIMUON_ANCHOR_DATA = ("D:\otus_program_data\dimuon_anchor")
$env:DIMUON_ANCHOR_OUT = $out
$env:PYTHONPATH = ("C:\Users\AhrixMarin\Desktop\otus_program\probes\dimuon_anchor\tmp_perf_bench\perf_stage\src")
$py = "C:\Users\AhrixMarin\AppData\Local\Programs\Python\Python310\python.exe"
$targs = @("-m","dimuon_anchor.fit_anchors_v2","--regions","jpsi","--steps","700","--lr","1e-3","--n-pairs","200000","--components","2","--sig-hi-a","0.06","--sig-hi-bc","0.01","--ftail","0.06","--mu-err","0.045","--w-mean","200","--w-skew","0","--mean-limit-bc","0.002","--seed","0","--common-dim","0","--common-hidden","32","--tag","perf700rss","--truth-source","data")
$gpuBase = 999999
for ($i=0; $i -lt 5; $i++) {
  $m = [int]((& nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) | Select-Object -First 1)
  if ($m -lt $gpuBase) { $gpuBase = $m }
  Start-Sleep -Milliseconds 300
}
$t0 = Get-Date
$proc = Start-Process -FilePath $py -ArgumentList $targs -PassThru -NoNewWindow -RedirectStandardOutput ("C:\Users\AhrixMarin\Desktop\otus_program\probes\dimuon_anchor\tmp_perf_bench\perf_train_rss_stdout.txt") -RedirectStandardError ("C:\Users\AhrixMarin\Desktop\otus_program\probes\dimuon_anchor\tmp_perf_bench\perf_train_rss_stderr.txt")
$peakRss = 0; $peakGpu = 0; $peakUtil = 0
while (-not $proc.HasExited) {
  try { $proc.Refresh(); $r = $proc.PeakWorkingSet64; if ($r -gt $peakRss) { $peakRss = $r } } catch {}
  try {
    $g = (& nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits) | Select-Object -First 1
    $parts = $g -split ","
    $mem = [int]$parts[0].Trim(); $util = [int]$parts[1].Trim()
    if ($mem -gt $peakGpu) { $peakGpu = $mem }
    if ($util -gt $peakUtil) { $peakUtil = $util }
  } catch {}
  Start-Sleep -Milliseconds 200
}
$proc.WaitForExit()
$wall = ((Get-Date) - $t0).TotalSeconds
Write-Output ("EXIT=" + $proc.ExitCode)
Write-Output ("WALL_S=" + [math]::Round($wall,2))
Write-Output ("PEAK_RSS_MB=" + [math]::Round($peakRss/1MB,1))
Write-Output ("GPU_BASE_MIB=" + $gpuBase)
Write-Output ("PEAK_GPU_TOTAL_MIB=" + $peakGpu)
Write-Output ("PEAK_GPU_DELTA_MIB=" + ($peakGpu - $gpuBase))
Write-Output ("GPU_UTIL_PEAK_PCT=" + $peakUtil)
Write-Output "---- stderr tail ----"
Get-Content ("C:\Users\AhrixMarin\Desktop\otus_program\probes\dimuon_anchor\tmp_perf_bench\perf_train_rss_stderr.txt") -Tail 25
Write-Output "---- stdout tail ----"
Get-Content ("C:\Users\AhrixMarin\Desktop\otus_program\probes\dimuon_anchor\tmp_perf_bench\perf_train_rss_stdout.txt") -Tail 20
