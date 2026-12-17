import json
p = r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/bench_information/seed_robustness/seed_readout_runs.json"
d = json.load(open(p, encoding="utf-8"))
e = list(d["runs"].values())[0]
print("entry keys:", list(e.keys()))
pri = e.get("priors", {})
print("priors keys:", list(pri.keys()))
print("priors[continuumReweighted] keys:", list(pri.get("continuumReweighted", {}).keys())[:20])
print("ratio:", pri.get("continuumReweighted", {}).get("signal_sigma_over_cms_mev"))
