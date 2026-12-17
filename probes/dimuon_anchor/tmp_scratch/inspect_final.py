import json
from pathlib import Path
def load(f): return json.loads(Path(f).read_text(encoding="utf-8"))
f=load("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fig_mass_response_v26.json")
print("checkpoint_sha256",f["checkpoint_sha256"])
for k,v in f["regions"].items():
    print(k, {kk:v[kk] for kk in ["median_model_over_data","chi2_ndf","ndf","ks"] if kk in v})
r=load("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/rebuild_preserved_quantities.json")
print("rebuild max_abs_change",r["max_abs_change"])
print("pt_ratio",r["pt_ratio_vs_m0_over_m"])
print("pt_rel",r["pt_relative_change"])
p=load("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fisher_fitted_point.json")
print("fitted_point",p["fitted_point"])
print("pearson_029 keys",list(p["pearson_029"].keys()))
for k in ["toy","fitted","fit_all_3p"]:
    if k in p["pearson_029"]: print(k,p["pearson_029"][k])
b=load("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fisher_by_cell_set.json")
print("table_3x2",json.dumps(b["table_3x2"],indent=1)[:2000])
print("suggested",b["suggested_sentence"])
t=load("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/paired_bootstrap_table1.json")
print("same_source",t["same_source"])
print("paper_claims",json.dumps(t["paper_claims"],indent=1)[:1800])
