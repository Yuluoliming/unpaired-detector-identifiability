
import json,numpy as np
s=json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/same_estimator_rerun.json"))
b=json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/baseline_benchmark.json"))
h=json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/family_hist_benchmark.json"))
v=json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v26_meanlim/hist_validation.json"))
print("s row sample", {k:s["rows"][0][k] for k in ["region","ieta","ipt","sigma_data_fit_MeV","sigma_sim_soft_MeV","sigma_data_soft_MeV"]})
print("h row sample", {k:v["regions"]["psi2s"]["rows"][0][k] for k in ["region","ieta","ipt","sigma_data_MeV"]} if "region" in v["regions"]["psi2s"]["rows"][0] else v["regions"]["psi2s"]["rows"][0].keys())
print("bench cells keys",b["cells"].keys())
print("famh keys",h["regions"]["psi2s"][0].keys())
print("famh sample",h["regions"]["psi2s"][0])
# aggregates
regions=("psi2s","ups1s")
fam_soft={(r,x["ieta"],x["ipt"]):float(x["abs_log_ratio"]) for r in regions for x in b["cells"]["roch-full"][r]}
fam_hist={(r,x["ieta"],x["ipt"]):float(x["abs_log_ratio"]) for r in regions for x in h["regions"][r]}
net_old={(r,x["ieta"],x["ipt"]):float(x["abs_log_ratio"]) for r in regions for x in b["cells"]["neural"][r]}
srows={(x["region"],x["ieta"],x["ipt"]):x for x in s["rows"]}
hrows={(r,x["ieta"],x["ipt"]):x for r,blk in v["regions"].items() for x in blk.get("rows",[])}
keys=sorted(fam_soft)
print("n",len(keys))
for nm,arr in [("fam_soft",np.array([fam_soft[k] for k in keys])),("fam_hist",np.array([fam_hist[k] for k in keys])),("net_old",np.array([net_old[k] for k in keys]))]:
 print(nm,"meanlogsq",np.mean(arr**2),"pass",np.mean(arr<=0.10),"median",np.median(arr))
soft=np.array([abs(np.log(float(srows[k]["sigma_sim_soft_MeV"])/float(hrows[k]["sigma_data_MeV"]))) for k in keys])
print("net_soft meanlogsq",np.mean(soft**2),"pass",np.mean(soft<=0.10),"median",np.median(soft))
