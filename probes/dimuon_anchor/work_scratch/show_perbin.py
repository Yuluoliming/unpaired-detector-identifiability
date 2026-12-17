import json
from pathlib import Path

R = Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml")
for tag in ("perbin_validation",):
    p = R / f"{tag}.json"
    if not p.exists():
        continue
    d = json.loads(p.read_text(encoding="utf-8"))
    print("checkpoint:", d["checkpoint"], "expect", round(d["expectation_ratio"], 3))
    for region, v in d["regions"].items():
        if not v.get("rows"):
            print(f"{region}: no bins")
            continue
        print(f"\n=== {region}  pass {v['n_pass']}/{v['n_bins']}  "
              f"median ratio/sqrt2 = {v['median_ratio_over_sqrt2']:.3f}")
        for x in v["rows"]:
            print(f"   |eta| {x['abseta'][0]:.1f}-{x['abseta'][1]:.1f} "
                  f"pT {x['apt'][0]:5.1f}-{x['apt'][1]:6.1f} "
                  f"data={x['sigma_data_MeV']:8.1f} sim={x['sigma_sim_MeV']:8.1f} "
                  f"ratio/sqrt2={x['ratio']/d['expectation_ratio']:6.3f}"
                  f"  {'ok' if x['d_sim_over_sqrt2'] <= d['tolerance'] else 'NO'}")
    print("\nOVERALL:", d["overall"])
