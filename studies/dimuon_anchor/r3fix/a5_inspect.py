
import json
for f in ["C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/same_estimator_retrain.v1.json","C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/same_estimator_retrain_seA_v1_s1.json","C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/family_hist_benchmark.json","C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/benchmark_seed_robustness.json"]:
    try:
        d=json.load(open(f))
    except Exception as e:
        print(f,"ERR",e); continue
    print("==",f)
    print("keys",list(d.keys())[:20])
    if "eval" in d:
        print("eval keys",list(d["eval"].keys()), "n_resample",d["eval"].get("n_resample"))
        for k in ("new","v26","family"):
            if k in d["eval"]:
                print(" ",k,json.dumps(d["eval"][k])[:400])
    if "train12" in d:
        print("train12",json.dumps(d["train12"])[:400])
