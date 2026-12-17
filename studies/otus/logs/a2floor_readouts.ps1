$ErrorActionPreference = 'Continue'
Set-Location 'C:\Users\AhrixMarin\Desktop\otus_program'
$log = 'C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/logs/A2floor_readouts.log'
function Note($m) { "$([DateTime]::Now.ToString('yyyy-MM-dd HH:mm:ss')) $m" | Out-File -FilePath $log -Append -Encoding utf8 }

Note 'waiting for Run_H_A2floor to finish'
for ($i = 0; $i -lt 720; $i++) {
    $rows = 0
    try { $rows = (Get-Content 'C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_H_A2floor/history.json' -Raw | ConvertFrom-Json).Count } catch { $rows = 0 }
    $py = Get-Process python -ErrorAction SilentlyContinue
    if ($rows -ge 180 -and -not $py) { break }
    Start-Sleep -Seconds 60
}
Note "training loop exited rows=$rows"

Note 'noise budget'
python C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_joint/fixed_z_noise_budget.py --checkpoint A2floor_stage2_best=C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_H_A2floor/best_RunHA2floor_stage2_stochastic_core.pt --checkpoint A2floor_stage3_best=C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_H_A2floor/best_RunHA2floor_stage3_stochastic_tail.pt --checkpoint A2floor_last=C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_H_A2floor/last_model.pt --checkpoint A2frozen_stage3_best=C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_H_A2frozen/best_RunHA2frozen_stage3_stochastic_tail.pt --checkpoint A2frozen_last=C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_H_A2frozen/last_model.pt --reference-checkpoint C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_H_A2floor/best_model.pt --output-dir C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_H_A2floor/noise_budget --device cuda *>> $log

foreach ($ck in @(
    @{l='stage2_best'; p='C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_H_A2floor/best_RunHA2floor_stage2_stochastic_core.pt'},
    @{l='stage3_best'; p='C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_H_A2floor/best_RunHA2floor_stage3_stochastic_tail.pt'},
    @{l='last'; p='C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_H_A2floor/last_model.pt'})) {
    Note "validation rescore $($ck.l)"
    python C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_joint/rescore_validation.py --checkpoint $ck.p --noise native --compare-zero --out "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_H_A2floor/validation_native_$($ck.l).json" --device cuda *>> $log
}

foreach ($ck in @(
    @{l='native_stage3'; p='C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_H_A2floor/best_RunHA2floor_stage3_stochastic_tail.pt'; c='1.0'; t='0.5'},
    @{l='native_last'; p='C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_H_A2floor/last_model.pt'; c='1.0'; t='0.5'})) {
    Note "native evaluation $($ck.l)"
    python C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_joint/run_joint.py --run H_A2floor --device cuda --evaluate-only --resume-checkpoint $ck.p --eval-noise-core $ck.c --eval-noise-tail $ck.t --evaluation-label $ck.l *>> $log
}

foreach ($ck in @(
    @{l='stage3_best'; p='C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_H_A2floor/best_RunHA2floor_stage3_stochastic_tail.pt'; pretty='A2floor stage3-best'},
    @{l='last'; p='C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_H_A2floor/last_model.pt'; pretty='A2floor last'})) {
    $d = "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_H_A2floor/upsilon_transfer_continuumReweighted_$($ck.l)"
    Note "upsilon transfer $($ck.l)"
    python C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_joint/upsilon/decode_prior.py --prior D:/otus_program_data/otus/data/upsilon_prior_continuumReweighted.hdf5 --checkpoint $ck.p --output "$d/decoded/upsilon_0j1j_prior_decoded_xspace.hdf5" --device cuda --overwrite *>> $log
    python C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_joint/upsilon/compare_prior_cms.py --prior "$d/decoded/upsilon_0j1j_prior_decoded_xspace.hdf5" --prior-dataset FDL/xData --sample-label "$($ck.pretty) + cont. reweight" --output-dir "$d/decoded_vs_cms" *>> $log
    python C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_joint/upsilon/evaluate_z_to_x.py --decoded "$d/decoded/upsilon_0j1j_prior_decoded_xspace.hdf5" --output-dir "$d/quantitative_z_to_x" --device cuda *>> $log
}

Note 'upsilon medians'
python C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_joint/upsilon_peak_medians.py --checkpoint A2floor_stage1=C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_H_A2floor/best_RunHA2floor_stage1_deterministic_warmup.pt --checkpoint A2floor_stage2=C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_H_A2floor/best_RunHA2floor_stage2_stochastic_core.pt --checkpoint A2floor_stage3=C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_H_A2floor/best_RunHA2floor_stage3_stochastic_tail.pt --checkpoint A2floor_last=C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_H_A2floor/last_model.pt --prior D:/otus_program_data/otus/data/upsilon_prior_continuumReweighted.hdf5 --output-dir C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_H_A2floor/upsilon_peak_medians --device cuda --max-events 400000 *>> $log

Note 'slice diagnostic native'
python C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_joint/slice_resolved_diagnostic.py --checkpoint C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_H_A2floor/best_RunHA2floor_stage3_stochastic_tail.pt --noise-core 1.0 --noise-tail 0.5 --output-dir C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_H_A2floor/slice_diagnostic_native_stage3_best --device cuda *>> $log

Note 'A2floor readouts done'
