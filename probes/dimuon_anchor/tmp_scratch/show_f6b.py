
import json
d=json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fisher_fitted_point.json"))
print(d["meta"]["inputs"])
print("k_w width", d["fitted_point"]["k_w"]["width_ratio_fitted_over_theta0"])
print("k_w", d["fitted_point"]["k_w"]["value"], d["fitted_point"]["k_w"]["meaning_in_code"])
for k in ["theta0","fitted","rochester_exact","fit_all_3p_in_sample","fit_all_5p_in_sample"]:
 for s in ["all19","training12","pt_lt_40"]:
  m=d["width_metrics"][k][s]
  print(k,s,m["pearson"],m["rms_log_ratio"],m["chi2_ndof"],m["n_pass_10pct"],m["n"])
print("boot toy",d["pearson_029"]["bootstrap"]["ci95"])
print("boot fit",d["pearson_029"]["fitted_point"]["bootstrap"]["ci95"])
print("boot 3p",d["pearson_029"]["fit_all_3p"]["bootstrap"]["ci95"])
print("cells",len(d["cells"]))
