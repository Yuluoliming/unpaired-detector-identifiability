$ErrorActionPreference = 'Continue'
Set-Location 'C:\Users\AhrixMarin\Desktop\otus_program'
$log = 'C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/logs/anchor_final_audit.log'
function Note($m) { "$([DateTime]::Now.ToString('yyyy-MM-dd HH:mm:ss')) $m" | Out-File -FilePath $log -Append -Encoding utf8 }

# Close out Run_H_anchor (the anchor-only single-variable attribution arm, which
# stopped at global epoch 92 of 180 with no final evaluation). Read-only: new
# files only, under a new final_audit/ subdirectory.
# Matched-epoch design: Run H's stage-2 best is g90 and the anchor arm died at
# g92, so those two are the closest matched pair. Stage-1 bests (both g20) are
# the common reference; H_fix's g21 stage-2 best and g180 last bracket the other
# two changes that were bundled with the anchor in cms_Joint_runH_fix.yaml.
$out = 'C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_H_anchor/final_audit'
New-Item -ItemType Directory -Force -Path $out | Out-Null

Note 'upsilon peak medians (matched checkpoints across Run H / anchor / H_fix)'
python C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_joint/upsilon_peak_medians.py `
  --checkpoint RunH_stage1_best_g20=C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_H/best_RunH_stage1_deterministic_warmup.pt `
  --checkpoint anchor_stage1_best_g20=C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_H_anchor/best_RunHanchor_stage1_deterministic_warmup.pt `
  --checkpoint RunH_stage2_best_g90=C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_H/best_RunH_stage2_stochastic_core.pt `
  --checkpoint anchor_stage2_best_g25=C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_H_anchor/best_RunHanchor_stage2_stochastic_core.pt `
  --checkpoint anchor_last_g92=C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_H_anchor/last_model.pt `
  --checkpoint Hfix_stage2_best_g21=C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_H_fix/best_RunHfix_stage2_stochastic_core.pt `
  --checkpoint Hfix_last_g180=C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_H_fix/last_model.pt `
  --prior D:/otus_program_data/otus/data/upsilon_prior_continuumReweighted.hdf5 `
  --output-dir "$out/upsilon_peak_medians" --device cuda --max-events 400000 *>> $log

Note 'noise budget (anchor arm vs the two arms it is attributed against)'
python C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_joint/fixed_z_noise_budget.py `
  --checkpoint anchor_stage1_best=C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_H_anchor/best_RunHanchor_stage1_deterministic_warmup.pt `
  --checkpoint anchor_stage2_best=C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_H_anchor/best_RunHanchor_stage2_stochastic_core.pt `
  --checkpoint anchor_last=C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_H_anchor/last_model.pt `
  --checkpoint RunH_stage2_best=C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_H/best_RunH_stage2_stochastic_core.pt `
  --checkpoint Hfix_last=C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_H_fix/last_model.pt `
  --output-dir "$out/noise_budget" --device cuda *>> $log

Note 'slice diagnostic (anchor last, native 1.0/0.25)'
python C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_joint/slice_resolved_diagnostic.py `
  --checkpoint C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_H_anchor/last_model.pt `
  --noise-core 1.0 --noise-tail 0.25 `
  --output-dir "$out/slice_diagnostic_native_last" --device cuda *>> $log

Note 'anchor final audit done'
