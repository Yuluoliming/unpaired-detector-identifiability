
import json, math
def stats(rows):
    rs=[r["ratio"] for r in rows]
    n=len(rs); pas=sum(1 for x in rs if abs(x-1)<=0.10)
    mls=sum(math.log(x)**2 for x in rs)/n
    med=sorted(abs(math.log(x)) for x in rs)[n//2]
    return dict(n=n,n_pass=pas,mean_log_sq=mls,median_abs_log=med)
for f in ["C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/same_estimator_retrain.v1.json","C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/same_estimator_retrain_seA_v1_s1.json"]:
    d=json.load(open(f)); ev=d["eval"]
    cells=d["benchmark"]["table"]["family_stored"]["out_of_sample_20"]["cells"]
    cells=set(cells)
    for arm in ("new","v26"):
        rows=[r for r in ev[arm] if (r["region"]+":"+str(r["ieta"])+","+str(r["ipt"])) in cells]
        for key,lab in (("ratio_fit_fit","fit"),("ratio_soft_fit","soft")):
            rr=[{"ratio":r[key]} for r in rows]
            print(f.split("/")[-1],arm,lab,stats(rr))
