import json, pathlib
for p in sorted(pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/bench_information/seed_robustness").glob("readout_*.json")):
    d = json.loads(p.read_text(encoding="utf-8"))
    pri = d.get("priors", {}).get("continuumReweighted", {})
    ratio = pri.get("signal_sigma_over_cms_mev")
    sigma = pri.get("signal_sigma_mev")
    med = pri.get("signal_median_minus_cms_fit_mev")
    fac = d.get("amplitude", {})
    print(p.name.replace("readout_Run_H_kneeAmpTrain_", "").replace(".json",""),
          "ratio=%.4f sigma=%.1f MeV median-CMS=%+.1f MeV factor_median=%.3f clamp_frac=%.3f" % (
          ratio, sigma, med, fac.get("factor_median", float("nan")),
          (fac.get("fraction_on_lower_clamp") if "fraction_on_lower_clamp" in fac else float("nan"))))
