import json
from pathlib import Path
d = json.loads(Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/bench_information/forward_budget/results.json").read_text())
for sample in ("jpsi","upsilon1s","z"):
    s = d["samples"][sample]
    print("==",sample,"sample keys:", list(s.keys())[:8])
    mo = s.get("marginal_only")
    print("  marginal_only type:", type(mo).__name__, (list(mo.keys())[:5] if isinstance(mo,dict) else mo))
    for seed, val in (mo.items() if isinstance(mo,dict) else []):
        tr = val.get("training",{}) if isinstance(val,dict) else {}
        print("   seed",seed,"std_z",val.get("reads",{}).get("width",{}).get("pooled_std_z"),
              "best_epoch",tr.get("best_epoch"),"sigma_final_median_log_width",tr.get("sigma_final_median_log_width"),
              "sigma_init",tr.get("sigma_init_log_width"))
