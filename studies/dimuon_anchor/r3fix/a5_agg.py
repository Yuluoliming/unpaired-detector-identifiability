
import json, math, statistics as st
from pathlib import Path
ROOT=Path(".")
files={0:ROOT/"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/same_estimator_retrain.v1.json"}
for s in (1,2,3): files[s]=ROOT/f"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/same_estimator_retrain_seA_v1_s{s}.json"
d0=json.load(open(files[0]))
cells=set(d0["benchmark"]["table"]["family_stored"]["out_of_sample_20"]["cells"])
def stats(rows,key):
    rs=[r[key] for r in rows]; n=len(rs)
    return dict(n=n,n_pass=sum(1 for x in rs if abs(x-1)<=0.10),
                mean_log_sq=sum(math.log(x)**2 for x in rs)/n,
                median_abs_log=sorted(abs(math.log(x)) for x in rs)[n//2])
per={}
for s,f in files.items():
    d=json.load(open(f)); ev=d["eval"]
    row={}
    for arm in ("new","v26"):
        rows=[r for r in ev[arm] if (r["region"]+":"+str(r["ieta"])+","+str(r["ipt"])) in cells]
        row[arm]={"fit":stats(rows,"ratio_fit_fit"),"soft":stats(rows,"ratio_soft_fit")}
    per[s]=row
fam=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/family_hist_benchmark.json"))["out_of_sample"]
fan=d0["benchmark"]["table"]["family_stored"]["out_of_sample_20"]
def agg(arm,est):
    xs=[per[s][arm][est]["mean_log_sq"] for s in (0,1,2,3)]
    ps=[per[s][arm][est]["n_pass"] for s in (0,1,2,3)]
    return dict(n_seeds=4,pass_counts=ps,pass_mean=st.mean(ps),pass_std=st.stdev(ps),pass_range=[min(ps),max(ps)],
                mean_log_sq_values=xs,mean_log_sq_mean=st.mean(xs),mean_log_sq_std=st.stdev(xs),
                mean_log_sq_range=[min(xs),max(xs)])
out={
 "meta":{"seeds":[0,1,2,3],"files":{str(k):str(v) for k,v in files.items()},
         "oos_cells":sorted(cells),"pass_tol":0.10,
         "estimators":{"fit":"fit_peak 施加到模拟直方图（Gaussian+quadratic background）","soft":"模型 soft_core 宽度估计器"},
         "note":"v26 与 family 的行为与 seed 无关；重训 4 个 seed（0 = R3.1 原结果，1-3 = A5 新跑）"},
 "retrain_seed_stats":agg("new","fit"),"retrain_seed_stats_soft":agg("new","soft"),
 "per_seed":{str(s):per[s] for s in per},
 "reference":{
   "v26_fit":per[0]["v26"]["fit"],"v26_soft":per[0]["v26"]["soft"],
   "family_fit":{"source":"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/family_hist_benchmark.json:out_of_sample","n":fam["n"],"n_pass":fam["n_pass"],"mean_log_sq":fam["mean_log_sq"],"median_abs_log":fam["median_abs_log"]},
   "family_soft_stored":{"source":"same_estimator_retrain.benchmark.table.family_stored.out_of_sample_20","n":fan["n"],"n_pass":fan["n_pass"],"mean_log_sq":fan["mean_log_sq"],"median_abs_log":fan["median_abs_log"]}},
 "comparisons":{}
}
a=out["retrain_seed_stats"]; b=out["retrain_seed_stats_soft"]; ref=out["reference"]
out["comparisons"]={
 "fit_retrain_vs_v26_mean_diff":ref["v26_fit"]["mean_log_sq"]-a["mean_log_sq_mean"],
 "fit_retrain_vs_v26_diff_over_seed_std":(ref["v26_fit"]["mean_log_sq"]-a["mean_log_sq_mean"])/a["mean_log_sq_std"],
 "soft_retrain_vs_v26_mean_diff":ref["v26_soft"]["mean_log_sq"]-b["mean_log_sq_mean"],
 "soft_retrain_vs_v26_diff_over_seed_std":(ref["v26_soft"]["mean_log_sq"]-b["mean_log_sq_mean"])/b["mean_log_sq_std"],
 "fit_retrain_vs_family_diff_over_seed_std":(a["mean_log_sq_mean"]-ref["family_fit"]["mean_log_sq"])/a["mean_log_sq_std"],
 "soft_retrain_vs_family_diff_over_seed_std":(b["mean_log_sq_mean"]-ref["family_soft_stored"]["mean_log_sq"])/b["mean_log_sq_std"]}
json.dump(out,open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/same_estimator_retrain_multiseed.json","w"),indent=1,allow_nan=False)
print(json.dumps(out["per_seed"],indent=1)[:2500])
print(json.dumps(out["comparisons"],indent=1))
print(json.dumps(out["retrain_seed_stats"]))
print(json.dumps(out["retrain_seed_stats_soft"]))
