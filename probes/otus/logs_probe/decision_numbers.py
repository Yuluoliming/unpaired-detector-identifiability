import json
from pathlib import Path
d = json.loads(Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/width_estimator_decision/results.json").read_text())
cal = d["calibration_split1"]
print("implied:", cal["implied_scale_per_region"], "s*:", cal["s_star"], "range:", cal["s_star_conservative_range"])
for row in d["assessment_split2"]["rows"]:
    if abs(row["scale"]-cal["s_star"])<1e-9:
        print(row["region"], "rms ratio", round(row["rms_ratio"],4), row["rms_ratio_ci"], "trim", round(row["trimmed_rms_ratio"],4), "meanstd", round(row["mean_std_ratio"],4), "robust", round(row["robust_ratio"],4))
print("upsilon:", [(round(r["scale"],4), round(r["sigma_over_cms"],4)) for r in d["upsilon_1s_held_out"]])
print("comparison:", {k: (round(v["implied_scale"]["jpsi"],3), round(v["implied_scale"]["z"],3), round(v["spread"],3)) for k,v in d["estimator_comparison_at_s_1_split2"].items()})
