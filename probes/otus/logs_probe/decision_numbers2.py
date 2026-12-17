import json
from pathlib import Path
d = json.loads(Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/width_estimator_decision/results.json").read_text())
cal = d["calibration_split1"]
s = cal["s_star"]
print("s* exact:", s)
for region, rows in d["assessment_split2"]["rows"].items():
    for row in rows:
        if abs(row["scale"]-s) < 1e-6:
            print(region, "scale", row["scale"], "rms", round(row["rms_ratio"],5), "ci", [round(x,5) for x in row["rms_ratio_ci"]],
                  "trim", round(row["trimmed_rms_ratio"],5), "meanstd", round(row["mean_std_ratio"],5), "robust", round(row["robust_ratio"],5))
print("upsilon rows:", [(round(r["scale"],5), round(r["sigma_over_cms"],5), round(r["sigma_mev"],2)) for r in d["upsilon_1s_held_out"]])
print("estimator comp:", {k: (round(v["implied_scale"]["jpsi"],4), round(v["implied_scale"]["z"],4), round(v["spread"],4)) for k,v in d["estimator_comparison_at_s_1_split2"].items()})
