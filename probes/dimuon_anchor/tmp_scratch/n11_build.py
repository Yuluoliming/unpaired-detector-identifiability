# -*- coding: utf-8 -*-
import csv, json, sys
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
def J(file,path): return {"kind":"json","file":file,"path":path}
def T(file,pattern,group=1,unique=True,match=0): return {"kind":"text","file":file,"pattern":pattern,"group":group,"unique":unique,"match":match}
def S(reason): return {"category":"structural","reason":reason}

# common-mode bound
add("cm_min_width_pct","smallest relative mass width in a usable cell, percent",T("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/common_mode_bound.json",r"never falls below ([0-9.]+)%"))
add("cm_bound_pct","model-independent common-mode bound, percent",T("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/common_mode_bound.json",r"sigma_cm \(relative\) < ([0-9.]+)%"))
add("cm_fit_chi2","chi2/ndf of the rejected two-parameter common-mode fit",J("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/common_mode_bound.json",["two_parameter_fit_rejected","chi2_ndf"]))
add("cm_fit_dof","degrees of freedom of the rejected two-parameter fit",J("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/common_mode_bound.json",["two_parameter_fit_rejected","dof"]))
# closure injection
add("cm_rho_low","injected variance fraction at the bound",J("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/common_mode_closure.json",["runs",1,"rho"]))
add("cm_rho_high","injected variance fraction at 6.4 percent amplitude",J("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/common_mode_closure.json",["runs",2,"rho"]))
add("cm_amp_low_pct","injected amplitude at the bound, percent",J("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/common_mode_closure.json",["runs",1,"amplitude_pct"]))
add("cm_amp_high_pct","injected amplitude at high rho, percent",J("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/common_mode_closure.json",["runs",2,"amplitude_pct"]))
add("cm_amp_low_frac","injected amplitude at the bound, fraction",expr="q['cm_amp_low_pct']/100.0")
add("cm_pass_zero","closure passes with zero common mode",J("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/common_mode_closure.json",["runs",0,"n_pass"]))
add("cm_bins_zero","closure bins with zero common mode",J("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/common_mode_closure.json",["runs",0,"n_bins"]))
add("cm_pass_low","closure passes at the bound",J("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/common_mode_closure.json",["runs",1,"n_pass"]))
add("cm_bins_low","closure bins at the bound",J("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/common_mode_closure.json",["runs",1,"n_bins"]))
add("cm_pass_high","closure passes at high rho",J("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/common_mode_closure.json",["runs",2,"n_pass"]))
add("cm_bins_high","closure bins at high rho",J("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/common_mode_closure.json",["runs",2,"n_bins"]))
add("cm_shift_jpsi_mev","mass shift from the common-mode bound at J/psi, MeV",expr="q['jpsi_pdg_mass']*q['cm_amp_low_frac']*1000.0")
add("cm_shift_ups_mev","mass shift from the common-mode bound at Upsilon(1S), MeV",expr="q['ups_pdg_mass']*q['cm_amp_low_frac']*1000.0")
# generator prior coverage and pair matrix
add("prior_populated_cells","number of cells populated by the generator prior after reweighting",J("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/ensemble_bias.json",["cells"]))
add("pair_matrix_3p_pearson","Pearson correlation of the data-calibrated three-parameter pair matrix with the cell pattern",J("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/pair_matrix_cov.json",["comparison","fit_all_3p","pearson"]))
# structural counts
for qid,reason in [
 ("two_angular_widths","two angular widths; definitional count"),
 ("two_muons_discussion","two muons sampled independently; definitional count"),
 ("two_parameter_form","two-parameter fit form; definitional count"),
 ("three_statements","three surviving statements; expository count"),
 ("four_parameter_projection","four-parameter projection; model definition"),
 ("best_four_cells","best four anchor cells; protocol count"),
 ("median_four_cells","median four anchor cells; protocol count"),
 ("one_fixed_response_disc","one fixed response; protocol statement"),
 ("two_truth_ensembles_a","two truth ensembles; protocol count"),
 ("two_truth_ensembles_b","two truth ensembles; protocol count"),
 ("two_things","two things that would change the result; expository count"),
 ("four_tests","four tests that would change the conclusions; protocol count"),
 ("three_parameter_matrix","three-parameter data-calibrated matrix; model definition"),
]:
    Q[qid]=S(reason)

A={}
def rng(start,qids):
    for i,qid in enumerate(qids): A[f"{start+i:04d}"]=qid
rng(909,["two_angular_widths","sigma_phi_over_a0","two_muons_discussion","cm_min_width_pct","cm_bound_pct","two_parameter_form","cm_fit_chi2","cm_fit_dof","cm_bound_pct","cm_rho_low","cm_amp_low_pct","cm_pass_zero","cm_bins_zero","cm_pass_low","cm_bins_low","cm_rho_high","cm_amp_high_pct","cm_pass_high","cm_bound_pct","cm_shift_jpsi_mev","cm_shift_ups_mev","three_statements","n_cells_total","four_parameter_projection","best_four_cells","scaling_best4","n_cells_usable","median_four_cells","scaling_median_about_fifty","one_fixed_response_disc","two_truth_ensembles_a","intrinsic_bias_median_reported","ensemble_bias_share_pct","two_truth_ensembles_b","two_things","prior_populated_cells","n_cells_total","four_tests","pearson_c","three_parameter_matrix","pair_matrix_3p_pearson"])
A["1051"]="cm_bins_high"
assert len(A)==42
data=yaml.safe_load((ROOT/"C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml").read_text(encoding="utf-8"))
dups=[k for k in Q if k in data["quantities"]]
assert not dups,dups
(ROOT/"C:/Users/AhrixMarin/Desktop/otus_program/probes/dimuon_anchor/tmp_scratch/n11_q.json").write_text(json.dumps(Q,ensure_ascii=False,indent=1),encoding="utf-8")
M={"0910":"sig2","0928":"sig1","0929":"sig1"}
(ROOT/"C:/Users/AhrixMarin/Desktop/otus_program/probes/dimuon_anchor/tmp_scratch/n11_map.json").write_text(json.dumps({k:[v,M.get(k,"auto")] for k,v in A.items()},ensure_ascii=False,indent=1),encoding="utf-8")
print("quantities",len(Q),"assignments",len(A))
