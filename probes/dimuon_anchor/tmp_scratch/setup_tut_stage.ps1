
$stage = "C:\Users\AhrixMarin\Desktop\otus_program\archive\dimuon_anchor\tmp_stages\tut_stage"
if (Test-Path $stage) { Remove-Item -Recurse -Force $stage }
New-Item -ItemType Directory -Force -Path $stage | Out-Null
Copy-Item -Recurse -Force "C:\Users\AhrixMarin\Desktop\otus_program\src\dimuon_anchor_release\*" $stage
New-Item -ItemType Directory -Force -Path "$stage\notebooks" | Out-Null
Copy-Item -Force "C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\release_src\notebooks\tutorial.ipynb" "$stage\notebooks\tutorial.ipynb"
Get-ChildItem $stage | Select-Object Name
Write-Output "--- pyproject present:"
Test-Path "$stage\pyproject.toml"
Test-Path "$stage\models\response_v26.pt"
Test-Path "$stage\data\fixture\part-0000.npz"
