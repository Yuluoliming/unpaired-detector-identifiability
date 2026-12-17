import json
p = r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/bench_information/seed_robustness/seed_readout_runs.json"
d = json.load(open(p, encoding="utf-8"))
print("runs keys:", list(d["runs"].keys()))
for k, e in d["runs"].items():
    pri = e.get("priors", {}).get("continuumReweighted", {})
    print(k, "ratio", pri.get("signal_sigma_over_cms_mev"), "seed", e.get("config_seed"), "epoch", e.get("global_epoch"))
