import json
from pathlib import Path
d = json.loads(Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/structured_width_ladder/results.json").read_text())
for region in ("jpsi","z"):
    print(region, "w1:", [(round(r["scale"],2), round(r["marginal_w1_gev"],4)) for r in d["rows"][region]])
    print("   ks:", [(round(r["scale"],2), round(r["marginal_ks"],4)) for r in d["rows"][region]])
    print("   min:", d["data_driven_scale_from_cms_marginal"][region]["marginal_w1_min_scale"], d["data_driven_scale_from_cms_marginal"][region]["marginal_ks_min_scale"])
