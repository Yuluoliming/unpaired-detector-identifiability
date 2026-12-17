
$ErrorActionPreference='SilentlyContinue'
$roots = @("C:\Users\AhrixMarin\Desktop\otus_program\legacy\dimuon_anchor","C:\Users\AhrixMarin\Desktop\otus_program\legacy\otus")
$skip = '\\\.dsh-project-memory\\|\\data\\|\\logs\\|\\outputs\\|\\experiments\\|\\tmp\\|__pycache__|\\\.git\\'
$exts = @('.py','.cc','.h','.sh','.md','.txt','.dat','.cmd','.json','.yaml','.yml','.log','.csv')
$kws = @('zwriter','Onia','Charmonium','Bottomonium','3S1','TimeShower:QED','PartonLevel:FSR','PhaseSpace:pTHatMin','443','553','zprior','upsilon_prior_continuumReweighted','cms_upsilon','cms_jpsi')
$out = @{}
foreach ($r in $roots) {
  $files = Get-ChildItem $r -Recurse -File -ErrorAction SilentlyContinue | Where-Object { $_.FullName -notmatch $skip -and $exts -contains $_.Extension -and $_.Length -lt 3000000 }
  $rec = @{ n_files_scanned = $files.Count; keywords = @{} }
  foreach ($k in $kws) {
    $hits = $files | Select-String -Pattern ([regex]::Escape($k)) -List -ErrorAction SilentlyContinue
    $names = @($hits | ForEach-Object { $_.Path.Replace($r + '\','') })
    $rec.keywords[$k] = @{ n_files = $names.Count; sample = @($names | Select-Object -First 5) }
  }
  $out[$r] = $rec
}
$out | ConvertTo-Json -Depth 6 | Set-Content -Encoding UTF8 "C:\Users\AhrixMarin\Desktop\otus_program\probes\otus_fastsim\work_scratch\e4_search_win.json"
$j = $out
foreach ($p in $j.Keys) { echo ("### " + $p + "  files=" + $j[$p].n_files_scanned); foreach ($k in $j[$p].keywords.Keys) { echo ("  {0,-38} {1}" -f $k, $j[$p].keywords[$k].n_files) } }
