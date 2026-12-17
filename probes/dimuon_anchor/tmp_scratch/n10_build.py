# -*- coding: utf-8 -*-
import csv, json, re, sys
from pathlib import Path
import yaml

ROOT=Path.cwd()
Q={}
def add(qid, desc, source=None, expr=None, category="result"):
    assert qid not in Q, qid
    d={"category":category,"description":desc}
    if expr is not None: d["expr"]=expr
    if source is not None: d["source"]=source
    Q[qid]=d

def J(file,path,**kw): return {"kind":"json","file":file,"path":path,**kw}
def T(file,pattern,group=1,unique=True,match=0): return {"kind":"text","file":file,"pattern":pattern,"group":group,"unique":unique,"match":match}
def C(value): return {"kind":"constant","value":value}
def U(reason): return {"kind":"unsourced","reason":reason}

# --- Z line shape and deconvolution ---
add("z_pdg_width","PDG Z width used in the fixed-width Voigt fit, GeV",C(2.4952),category="literature")
add("z_pdg_mass","PDG Z mass, GeV",C(91.1876),category="literature")
add("z_deconv_sigma_gev","prior-deconvolution Z Gaussian sigma, GeV",expr="q['z_fitted_sigma']/1000.0")
add("z_fixed_sigma_gev","fixed-PDG-width Z Gaussian sigma, GeV",expr="q['z_ref_sigma']/1000.0")
add("z_gamma_over_sigma_deconv","Gamma_Z over deconvolved sigma",expr="q['z_pdg_width']/q['z_deconv_sigma_gev']")
add("z_gamma_over_sigma_fixed","Gamma_Z over fixed-width sigma",expr="q['z_pdg_width']/q['z_fixed_sigma_gev']")
add("z_free_gamma","free Lorentzian width in the inclusive Z fit, GeV",J("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/anchoring/z_anchor_corrected.json",["inclusive","free_gamma","gamma"]))
add("z_anchor_free_sigma_gev","free-width Voigt Gaussian sigma in the inclusive Z fit, GeV",J("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/anchoring/z_anchor_corrected.json",["inclusive","free_gamma","sigma"]))
add("z_free_width_gauss_mev","free-width Voigt Gaussian sigma, MeV",expr="q['z_anchor_free_sigma_gev']*1000.0")
add("z_gamma_excess_pct","free gamma above PDG, percent",expr="(q['z_free_gamma']/q['z_pdg_width']-1.0)*100.0")
add("z_prior_chi2","chi2/ndf of the prior deconvolution",J("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/z_prior_resolution.json",["chi2_ndf"]))
add("z_fixed_chi2","chi2/ndf of the fixed-PDG-width Gaussian",J("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/anchoring/z_anchor_corrected.json",["inclusive","fixed_gamma","chi2_ndf"]))
for i in range(4):
    add(f"z_per_eta_free_{i}",f"free Z sigma in eta slice {i}, GeV",J("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/anchoring/z_anchor_corrected.json",["per_eta",i,"free_gamma","sigma"]))
    add(f"z_per_eta_fixed_{i}",f"fixed Z sigma in eta slice {i}, GeV",J("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/anchoring/z_anchor_corrected.json",["per_eta",i,"fixed_gamma","sigma"]))
    add(f"z_per_eta_ratio_{i}",f"fixed over free Z sigma in eta slice {i}",expr=f"q['z_per_eta_fixed_{i}']/q['z_per_eta_free_{i}']")
add("z_per_eta_ratio_min","smallest fixed/free Z sigma ratio over four eta slices",expr="min([q['z_per_eta_ratio_0'],q['z_per_eta_ratio_1'],q['z_per_eta_ratio_2'],q['z_per_eta_ratio_3']])")
add("z_per_eta_ratio_max","largest fixed/free Z sigma ratio over four eta slices",expr="max([q['z_per_eta_ratio_0'],q['z_per_eta_ratio_1'],q['z_per_eta_ratio_2'],q['z_per_eta_ratio_3']])")
add("z_free_voigt_gauss_807","old free-width Voigt Gaussian value, MeV",J("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/anchoring/z_anchor_corrected.json",["inclusive","old_table_value_MeV"]))
add("z_excess_vs_807_pct","prior width excess over the 807 MeV free-width value, percent",expr="(q['z_fitted_sigma']/q['z_free_voigt_gauss_807']-1.0)*100.0")

# --- Z position arm ---
add("z_gen_peak_gev","generator-level Z peak, GeV",T("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/mc/00_mg5_pythia_setup.md",r"Z 真值层\*\*中位质量 = \*\*(90\.791)"))
add("z_data_peak_gev","data Z peak, GeV",T("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/mc/00_mg5_pythia_setup.md",r"真实数据峰 = \*\*(90\.808)"))
add("z_peak_diff_pct","generator minus data Z peak, percent",expr="abs(float(q['z_gen_peak_gev'])/float(q['z_data_peak_gev'])-1.0)*100.0")
add("z_pdg_offset_pct","data Z peak below PDG, percent",expr="abs(q['z_pdg_mass']/float(q['z_data_peak_gev'])-1.0)*100.0")
add("z_pdg_pos_pass","position-only closure passes with PDG-mass Z truth",J("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v29_withz/hist_validation.json",["overall_primary","n_pass"]))
add("noz_closure_pass","closure passes of the delivered no-Z model",J("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v26_meanlim/hist_validation.json",["overall_primary","n_pass"]))
for i,s in enumerate(["v30z_fsr","v30z_fsr_s1","v30z_fsr_s2"]):
    add(f"z_prior_seed_pass_{i}",f"prior-Z closure passes, seed {i}",J(f"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/{s}/hist_validation.json",["overall_primary","n_pass"]))
add("z_prior_pass_min","lowest prior-Z seed pass count",expr="min([q['z_prior_seed_pass_0'],q['z_prior_seed_pass_1'],q['z_prior_seed_pass_2']])")
add("z_prior_pass_max","highest prior-Z seed pass count",expr="max([q['z_prior_seed_pass_0'],q['z_prior_seed_pass_1'],q['z_prior_seed_pass_2']])")
for i,s in enumerate(["v29_seed1","v29_seed2","v30_seed4"]):
    add(f"noz_seed_pass_{i}",f"no-Z closure passes for seed variant {i}",J(f"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/{s}/hist_validation.json",["overall_primary","n_pass"]))
add("noz_seed_pass_min","lowest no-Z seed pass count",expr="min([q['noz_seed_pass_0'],q['noz_seed_pass_1'],q['noz_seed_pass_2']])")
add("noz_seed_pass_max","highest no-Z seed pass count",expr="max([q['noz_seed_pass_0'],q['noz_seed_pass_1'],q['noz_seed_pass_2']])")
add("z_position_gain_low","lower end of the claimed position-arm gain, slices",U("no artifact states the gain range; the three prior-Z seeds and three no-Z seeds do not support a one-to-five-slice range"))
add("z_position_gain_high","upper end of the claimed position-arm gain, slices",U("no artifact states the gain range; the three prior-Z seeds and three no-Z seeds do not support a one-to-five-slice range"))
add("z_fit_window_low","lower edge of the Z same-estimator fit window, GeV",J("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/z_cellwise_fixedgamma.json",["meta","z_fit_window",0]))
add("z_fit_window_high","upper edge of the Z same-estimator fit window, GeV",J("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/z_cellwise_fixedgamma.json",["meta","z_fit_window",1]))
for i in range(4):
    add(f"z_model_over_data_{i}",f"model over data Z resolution width in high-pT cell {i}",J("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/z_cellwise_fixedgamma.json",["headline","model_over_data_40_200",i,"ratio"]))
add("z_model_over_data_min","smallest model over data Z width ratio",expr="min([q['z_model_over_data_0'],q['z_model_over_data_1'],q['z_model_over_data_2'],q['z_model_over_data_3']])")
add("z_model_over_data_max","largest model over data Z width ratio",expr="max([q['z_model_over_data_0'],q['z_model_over_data_1'],q['z_model_over_data_2'],q['z_model_over_data_3']])")
add("z_withdrawn_ratio_low","withdrawn cross-estimator Z/Jpsi ratio, lower end",U("withdrawn cross-estimator ratio; docs/CURRENT_VALUES.md:46 records the withdrawal"))
add("z_withdrawn_ratio_high","withdrawn cross-estimator Z/Jpsi ratio, upper end",U("withdrawn cross-estimator ratio; docs/CURRENT_VALUES.md:46 records the withdrawal"))

# --- kinematic coverage ---
for reg,qid in [("jpsi","jpsi_median_mu_pt"),("psi2s","psi2s_median_mu_pt"),("ups1s","ups_median_mu_pt"),("z","z_median_mu_pt")]:
    add(qid,f"median muon pT in the {reg} sample, GeV",J("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/kinematic_coverage.json",["measured_coverage",reg,"p50"]))
add("z_frac_pt40_raw","fraction of Z muons above 40 GeV",J("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/kinematic_coverage.json",["measured_coverage","z","frac_pt_gt_40"]))
add("z_frac_pt40","percentage of Z muons above 40 GeV",expr="q['z_frac_pt40_raw']*100.0")
add("jpsi_frac_pt40_raw","fraction of J/psi muons above 40 GeV",J("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/kinematic_coverage.json",["measured_coverage","jpsi","frac_pt_gt_40"]))
add("jpsi_frac_pt40","percentage of J/psi muons above 40 GeV",expr="q['jpsi_frac_pt40_raw']*100.0")

# --- high-pT anchors ---
for i in range(3):
    add(f"highpt_jpsi_n_{i}",f"J/psi window events in high-pT eta cell {i}",J("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/z_cellwise_fixedgamma.json",["headline","jpsi_40_200",i,"n"]))
    add(f"highpt_jpsi_sigma_{i}",f"J/psi width in high-pT eta cell {i}, MeV",J("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/z_cellwise_fixedgamma.json",["headline","jpsi_40_200",i,"sigma_MeV"]))
    add(f"highpt_jpsi_rel_{i}",f"J/psi sigma over mu in high-pT eta cell {i}, percent",J("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/z_cellwise_fixedgamma.json",["headline","jpsi_40_200",i,"rel_sigma_percent"]))
add("closure_data_gate","minimum data events per closure slice",T("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/validate_hist.py",r"MIN_DATA = (20_000)"))
for i in range(3):
    add(f"z_matched_sigma_{i}",f"Z weighted total width in eta bin {i}, MeV",J("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/matched_pt_jpsi_z.json",["rows",i,"z_weighted_sigma_MeV"]))
add("z_matched_sigma_min","smallest Z weighted total width, MeV",expr="min([q['z_matched_sigma_0'],q['z_matched_sigma_1'],q['z_matched_sigma_2']])")
add("z_matched_sigma_max","largest Z weighted total width, MeV",expr="max([q['z_matched_sigma_0'],q['z_matched_sigma_1'],q['z_matched_sigma_2']])")
for i in range(3):
    add(f"z_abs_ratio_{i}",f"Z over J/psi absolute total width ratio in eta bin {i}",J("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/z_cellwise_fixedgamma.json",["headline","paper","absolute_ratio_total",i]))
    add(f"z_rel_total_{i}",f"Z over J/psi relative width ratio in eta bin {i}",J("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/z_cellwise_fixedgamma.json",["headline","paper","rel_ratio_total",i]))
    add(f"z_abs_deconv_{i}",f"Z over J/psi deconvolved absolute ratio in eta bin {i}",J("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/z_cellwise_fixedgamma.json",["headline","paper","absolute_ratio_deconvolved",i]))
    add(f"z_rel_deconv_{i}",f"Z over J/psi deconvolved relative ratio in eta bin {i}",J("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/z_cellwise_fixedgamma.json",["headline","paper","rel_ratio_deconvolved",i]))
add("z_abs_ratio_min","smallest Z/Jpsi absolute width ratio",expr="min([q['z_abs_ratio_0'],q['z_abs_ratio_1'],q['z_abs_ratio_2']])")
add("z_abs_ratio_max","largest Z/Jpsi absolute width ratio",expr="max([q['z_abs_ratio_0'],q['z_abs_ratio_1'],q['z_abs_ratio_2']])")
add("z_rel_total_min","smallest Z/Jpsi relative width ratio",expr="min([q['z_rel_total_0'],q['z_rel_total_1'],q['z_rel_total_2']])")
add("z_rel_total_max","largest Z/Jpsi relative width ratio",expr="max([q['z_rel_total_0'],q['z_rel_total_1'],q['z_rel_total_2']])")
add("z_abs_deconv_min","smallest deconvolved Z/Jpsi absolute ratio",expr="min([q['z_abs_deconv_0'],q['z_abs_deconv_1'],q['z_abs_deconv_2']])")
add("z_abs_deconv_max","largest deconvolved Z/Jpsi absolute ratio",expr="max([q['z_abs_deconv_0'],q['z_abs_deconv_1'],q['z_abs_deconv_2']])")
add("z_rel_deconv_min","smallest deconvolved Z/Jpsi relative ratio",expr="min([q['z_rel_deconv_0'],q['z_rel_deconv_1'],q['z_rel_deconv_2']])")
add("z_rel_deconv_max","largest deconvolved Z/Jpsi relative ratio",expr="max([q['z_rel_deconv_0'],q['z_rel_deconv_1'],q['z_rel_deconv_2']])")
for i,idx in enumerate([38,39,40]):
    add(f"z_voigt_{i}",f"free-Voigt Gaussian component in high-pT Z cell {i}, MeV",J("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fit_consistency.json",["per_slice",idx,"anchor_MeV"]))
add("z_voigt_min","smallest free-Voigt Gaussian component, MeV",expr="min([q['z_voigt_0'],q['z_voigt_1'],q['z_voigt_2']])")
add("z_voigt_max","largest free-Voigt Gaussian component, MeV",expr="max([q['z_voigt_0'],q['z_voigt_1'],q['z_voigt_2']])")
for i in range(3):
    add(f"z_ratio_rel_{i}",f"Z/Jpsi relative ratio in eta bin {i}",J("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/z_cellwise_fixedgamma.json",["headline","ratio_rel_40_200",i,"ratio"]))
add("z_ratio_rel_refit","Z/Jpsi relative ratio in eta bin 3 with the refit",J("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/z_cellwise_fixedgamma.json",["training_cells_12","3,2","z_over_jpsi_rel"]))
add("z_training_ok","training cells with a usable Z counterpart",J("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/z_cellwise_fixedgamma.json",["headline","training_counts","n_ok"]))
add("z_reweight_bound_pct","claimed bound on the Z width change under pT reweighting, percent",U("the measured maximum shift is 3.4 percent; no artifact states 8 percent"))
add("jpsi_width_low_gev","J/psi width in the lowest-pT barrel cell, GeV",J("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/anchoring/summary.json",["regions","jpsi","slices",0,"fit","sigma"]))
add("jpsi_width_low_mev","J/psi width in the lowest-pT barrel cell, MeV",expr="q['jpsi_width_low_gev']*1000.0")
add("z_highpt_factor","rise from the lowest J/psi cell to the 40-200 GeV barrel cell",expr="q['highpt_jpsi_sigma_0']/q['jpsi_width_low_mev']")
add("model_a0_3p5_pct","model single-muon resolution at 3.5 GeV, percent",J("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/resolution_curve_mechanism.json",["model_prediction","sd_a_pct_vs_pt","3.5"]))
add("model_a0_100_pct","model single-muon resolution at 100 GeV, percent",J("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/resolution_curve_mechanism.json",["model_prediction","sd_a_pct_vs_pt","100"]))
add("pt_100","reference high pT, GeV",C(100.0),category="input")
add("b_pt_100_pct","b times pT at 100 GeV, percent",expr="q['theta0_b']*q['pt_100']*100.0")
add("b_curvature_1p5_claim","quoted curvature percentage in the earlier text",U("paper says 1.5 percent; b*pT at 100 GeV is 3.3 percent and the b^2 pT^2 term is 0.11 percent; no artifact supports 1.5"))
add("ups2s_pdg_mass","PDG Upsilon(2S) mass, GeV",C(10.0233),category="literature")

# --- table rows ---
for i,idx in enumerate([1,3,6]):
    add(f"z_table_count_{i}",f"Z window events in table row {i}",J("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/anchoring/summary.json",["regions","z","slices",idx,"n_window"]))
    add(f"z_table_mu_{i}",f"Z fitted peak in table row {i}, GeV",J("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/anchoring/summary.json",["regions","z","slices",idx,"fit","mu"]))
    add(f"z_table_voigt_{i}",f"Z free-Voigt Gaussian component in table row {i}, MeV",expr=f"q['z_voigt_{i}']")
    add(f"z_table_rel_{i}",f"Z sigma over mu in table row {i}, percent",expr=f"q['z_table_voigt_{i}']/(q['z_table_mu_{i}']*1000.0)*100.0")

# --- truth map and opening angle ---
add("map_angle_scale_rad","claimed common-scale angle preservation of the mass map, rad",U("no current artifact; deliverables/00_QUESTIONS_replies_and_new.md:14 says the value was deleted or changed"))
add("pair_pt_rms_pct","rms pair pT change in the mass-constrained toy, percent",U("toy check has no stored artifact"))
add("lab_angle_rms_rad","claimed reconstructed-versus-generator lab-angle rms, rad",U("projection_angular_bias.json gives per-muon eta 1.0e-5 and phi 1.2e-5 rad, pair dphi 1.9e-5 rad, maxima 4.4e-4 and 9.4e-4; no 1.0e-4 artifact"))
add("truth_scale_median_pct","median applied mass scale, percent",expr="q['truth_scale_median']*100.0")
add("truth_scale_median","median applied mass scale",J("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/truth_construction_shift.json",["applied_mass_scale_median"]))
add("truth_band_confidence_pct","confidence level of the quoted pT-shift band, percent",T("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/deliverables/00_QUESTIONS_unanswerable.md",r"(68)% 带是",unique=True))
add("truth_band_low_pct","lower edge of the pT-shift band, percent",T("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/deliverables/00_QUESTIONS_unanswerable.md",r"68% 带是 \$\[(-1\.7)\\%",unique=True))
add("truth_band_high_pct","upper edge of the pT-shift band, percent",T("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/deliverables/00_QUESTIONS_unanswerable.md",r"68% 带是 \$\[-1\.7\\%,?\+([0-9.]+)\\%",unique=True))
add("truth_constant_term_pct","constant term of the fitted response, percent",expr="q['theta0_a0']*100.0")
add("angle_gain_raw","worst-direction gain from the raw opening-angle width",J("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/observable_gain.json",["raw_width_version","improvement"]))
add("angle_gain_analytic","worst-direction gain from the analytic opening-angle residual",J("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/angle_residual.json",["bracket","analytic_residual"]))
add("angle_gain_truth","worst-direction gain from the per-event truth residual",J("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/observable_gain.json",["improvement_factor"]))
add("angle_residual_median_mrad","median analytic opening-angle residual, mrad",J("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/angle_residual.json",["median_analytic_residual_mrad"]))
add("angle_width_per_sigma_phi_mrad","opening-angle width change per unit sigma_phi, mrad",J("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/angle_residual.json",["why_practical_fails","width_change_per_unit_s_phi_mrad"]))
add("angle_relative_sensitivity","relative opening-angle sensitivity to sigma_phi",J("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/angle_residual.json",["why_practical_fails","relative_sensitivity"]))
add("angle_assumed_precision","assumed per-cell measurement precision",J("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/angle_residual.json",["why_practical_fails","assumed_precision"]))
add("angle_deficit_factor","factor by which sigma_phi sits below the width resolution",J("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/angle_residual.json",["why_practical_fails","deficit_factor"]))
add("per_event_fit_events","events in the per-event angular fit",J("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/per_event_sigma_phi.json",["n_events"]))
add("per_event_stat_precision","statistical precision on sigma_phi from 20,000 events, rad",J("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/per_event_sigma_phi.json",["per_event_angular_fit","synthetic_uncertainty"]))
add("per_event_rebuilt_low","rebuilt-truth sigma_phi at the lowest injection, rad",J("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/per_event_injection_multiseed.json",["rows",0,"rebuilt_median"]))
add("per_event_rebuilt_high","rebuilt-truth sigma_phi at the highest injection, rad",J("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/per_event_injection_multiseed.json",["rows",2,"rebuilt_median"]))
add("per_event_rebuilt_low_e6","rebuilt-truth sigma_phi at the lowest injection, 1e-6 rad",expr="q['per_event_rebuilt_low']*1e6")
add("per_event_rebuilt_high_e6","rebuilt-truth sigma_phi at the highest injection, 1e-6 rad",expr="q['per_event_rebuilt_high']*1e6")
add("per_event_rebuilt_percent","rebuilt-truth fraction of the lowest injection, percent",J("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/per_event_injection_multiseed.json",["rows",0,"rebuilt_over_inj_median"]))
add("per_event_rebuilt_percent_pct","rebuilt-truth fraction of the lowest injection, percent",expr="q['per_event_rebuilt_percent']*100.0")
add("known_recovery_low","known-truth recovered sigma_phi at the lowest injection, in units of 1e-4",expr="q['per_event_known_low']/1e-4")
add("per_event_known_low","known-truth recovered sigma_phi at the lowest injection, rad",J("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/per_event_injection_multiseed.json",["rows",0,"known_median"]))
add("known_recovery_mid_e4","known-truth recovered sigma_phi at the middle injection, in units of 1e-4",expr="q['per_event_known_mid']*1e4")
add("per_event_known_mid","known-truth recovered sigma_phi at the middle injection, rad",J("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/per_event_injection_multiseed.json",["rows",1,"known_median"]))
add("known_recovery_high_e4","known-truth recovered sigma_phi at the highest injection, in units of 1e-4",expr="q['per_event_known_high']*1e4")
add("per_event_known_high","known-truth recovered sigma_phi at the highest injection, rad",J("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/per_event_injection_multiseed.json",["rows",2,"known_median"]))

# structural quantities
for qid,reason in [
 ("two_roles_structural","two roles of the Z; expository count"),
 ("three_width_variants","three line-shape variants; protocol count"),
 ("four_eta_slices","four |eta| slices; binning definition"),
 ("three_position_bins","three position-only bins; protocol count"),
 ("one_training_set","one training set; protocol statement"),
 ("three_mass_regions","three narrow resonance regions; protocol count"),
 ("one_kinematic_regime","one kinematic regime; expository statement"),
 ("three_highpt_cells","three high-pT J/psi cells; protocol count"),
 ("one_eta_bin","one |eta| bin; binning definition"),
 ("quoted_unsupported_range","quoted response range that the same paragraph rejects; not a result"),
 ("two_response_projection","response plus projection, two terms; definitional"),
 ("three_summaries_structural","three opening-angle summaries; protocol count"),
 ("one_usable_route","one usable route; expository count"),
 ("one_route_structural","one route; expository count"),
 ("two_orders_structural","two orders of magnitude; expository statement"),
 ("ten_factor_structural","factor of ten; expository scale"),
 ("three_orders_structural","three orders of magnitude; expository statement"),
]:
    Q[qid]={"category":"structural","reason":reason}

# Assignment, 194 entries in occurrence order
A={}
def rng(start,qids):
    for i,qid in enumerate(qids): A[f"{start+i:04d}"]=qid
rng(717,["two_roles_structural","z_deconv_sigma_gev","z_gamma_over_sigma_deconv","z_fixed_sigma_gev","z_free_gamma","z_gamma_excess_pct","z_pdg_width","z_free_width_gauss_mev","z_ref_sigma","z_fitted_sigma","z_prior_chi2","z_ref_sigma","z_fixed_chi2","z_fitted_sigma","z_ref_sigma","z_lineshape_pct","z_free_width_gauss_mev","three_width_variants","z_per_eta_ratio_min","z_per_eta_ratio_max","four_eta_slices","z_gamma_excess_pct","z_lineshape_pct","z_free_voigt_gauss_807","z_excess_vs_807_pct"])
rng(742,["z_gen_peak_gev","z_data_peak_gev","z_peak_diff_pct","z_pdg_offset_pct","z_pdg_offset_pct","three_position_bins","z_pdg_pos_pass","closure_total","noz_closure_pass","closure_total","three_position_bins","z_prior_pass_min","z_prior_pass_max","closure_total","three_position_bins","noz_seed_pass_min","noz_seed_pass_max","closure_total","z_position_gain_low","z_position_gain_high","z_fit_window_low","z_fit_window_high","z_model_over_data_min","z_model_over_data_max","z_withdrawn_ratio_low","z_withdrawn_ratio_high","one_training_set"])
rng(769,["three_mass_regions","jpsi_median_mu_pt","psi2s_median_mu_pt","ups_median_mu_pt","three_mass_regions","three_mass_regions","one_kinematic_regime","three_mass_regions","z_median_mu_pt","z_frac_pt40","pt_edge_40","jpsi_frac_pt40","three_highpt_cells","pt_edge_40","pt_edge_200","highpt_jpsi_n_0","highpt_jpsi_n_1","highpt_jpsi_n_2","highpt_jpsi_sigma_0","highpt_jpsi_sigma_1","highpt_jpsi_sigma_2","truth_pairs","threshold_min_count","closure_data_gate"])
rng(793,["z_matched_sigma_min","z_matched_sigma_max","z_abs_ratio_min","z_abs_ratio_max","z_rel_total_min","z_rel_total_max","z_abs_deconv_min","z_abs_deconv_max","z_rel_deconv_min","z_rel_deconv_max","z_voigt_min","z_voigt_max","z_ratio_rel_0","z_ratio_rel_1","z_ratio_rel_2","z_ratio_rel_refit","z_training_ok","n_train_anchors","one_eta_bin","z_reweight_bound_pct","pt_edge_40","pt_edge_40","pt_edge_200","quoted_unsupported_range","quoted_unsupported_range","jpsi_width_low_mev","pt_edge_3p5","pt_edge_5","highpt_jpsi_sigma_0","pt_edge_40","pt_edge_200","z_highpt_factor","model_a0_3p5_pct","pt_edge_3p5","pt_100","theta0_b","b_pt_100_pct","pt_100","b_curvature_1p5_claim","ups2s_pdg_mass","z_pdg_mass"])
rng(834,["eta_edge_0","eta_edge_0p6","highpt_jpsi_n_0","highpt_jpsi_sigma_0","highpt_jpsi_rel_0","eta_edge_0p6","eta_edge_1p2","highpt_jpsi_n_1","highpt_jpsi_sigma_1","highpt_jpsi_rel_1","eta_edge_1p2","eta_edge_1p8","highpt_jpsi_n_2","highpt_jpsi_sigma_2","highpt_jpsi_rel_2","eta_edge_0","eta_edge_0p6","z_table_count_0","z_table_voigt_0","z_table_rel_0","eta_edge_0p6","eta_edge_1p2","z_table_count_1","z_table_voigt_1","z_table_rel_1","eta_edge_1p2","eta_edge_1p8","z_table_count_2","z_table_voigt_2","z_table_rel_2","pt_edge_40","pt_edge_200","three_highpt_cells","threshold_min_count","closure_data_gate","z_abs_ratio_min","z_abs_ratio_max"])
rng(871,["map_angle_scale_rad","pair_pt_rms_pct","lab_angle_rms_rad","map_angle_scale_rad","truth_scale_median_pct","truth_band_confidence_pct","truth_band_low_pct","truth_band_high_pct","truth_constant_term_pct","two_response_projection","three_summaries_structural","two_muons","angle_gain_raw","angle_gain_analytic","angle_gain_truth","one_usable_route","angle_residual_median_mrad","sigma_phi_injected_low","angle_width_per_sigma_phi_mrad","angle_relative_sensitivity","angle_assumed_precision","angle_deficit_factor","one_route_structural","per_event_fit_events","per_event_stat_precision","two_orders_structural","lab_angle_rms_rad","per_event_rebuilt_low_e6","per_event_rebuilt_high","per_event_rebuilt_percent_pct","ten_factor_structural","known_recovery_low","known_recovery_mid_e4","per_event_known_high","sigma_phi_injected_low","sigma_phi_injected_mid","sigma_phi_injected_high","three_orders_structural"])
A["1049"]="z_gamma_over_sigma_fixed"; A["1050"]="z_gamma_over_sigma_fixed"
exp=[f"{i:04d}" for i in range(717,909)]+["1049","1050"]
assert set(A)==set(exp), (len(A),len(exp),sorted(set(exp)-set(A))[:10],sorted(set(A)-set(exp))[:10])
assert len(A)==194

# overlap with existing quantities
data=yaml.safe_load((ROOT/"C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml").read_text(encoding="utf-8"))
dups=[k for k in Q if k in data["quantities"]]
assert not dups, dups
(ROOT/"C:/Users/AhrixMarin/Desktop/otus_program/probes/dimuon_anchor/tmp_scratch/n10_q.json").write_text(json.dumps(Q,ensure_ascii=False,indent=1),encoding="utf-8")
(ROOT/"C:/Users/AhrixMarin/Desktop/otus_program/probes/dimuon_anchor/tmp_scratch/n10_map.json").write_text(json.dumps({k:[v,"auto"] for k,v in A.items()},ensure_ascii=False,indent=1),encoding="utf-8")
print("quantities",len(Q),"assignments",len(A))
