import json
d = json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/bench_information/seed_robustness/results.json", encoding="utf-8"))
print("predeclared_rule:", json.dumps(d["predeclared_rule"], indent=1)[:600])
print("\nseed_values:", d["seed_values"])
print("\nper_seed:")
for k, v in d["per_seed"].items():
    cr = v.get("priors",{}).get("continuumReweighted",{})
    ck = v.get("priors",{}).get("ckkwl_independent",{})
    amp = v.get("amplitude",{})
    print(" ", k, "seed", v.get("config_seed"), "epoch", v.get("global_epoch"),
          "sigma", cr.get("signal_sigma_mev"), "ratio", round(cr.get("signal_sigma_over_cms_mev",0),4),
          "ckkwl", round(ck.get("signal_sigma_over_cms_mev",0),4),
          "med-CMS", round(cr.get("signal_median_minus_cms_fit_mev",0),1),
          "factor_median", round(amp.get("factor_median",0),3) if amp else None)
print("\nstats:", json.dumps(d["stats"], indent=1)[:1500])
print("\ngpu_peak_memory:", d["gpu_peak_memory"])
print("\ntraining_exit_codes:", d["training_exit_codes"])
print("\nreference_single_seed_run:", json.dumps(d["reference_single_seed_run"], indent=1)[:800])
