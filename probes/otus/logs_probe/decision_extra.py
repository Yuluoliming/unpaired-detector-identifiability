import json
from pathlib import Path
d = json.loads(Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/width_estimator_decision/results.json").read_text())
s = d["calibration_split1"]["s_star"]
print("s* exact:", s)
for region, rows in d["assessment_split2"]["rows"].items():
    for row in rows:
        if abs(row["scale"]-1.0) < 1e-9:
            q = row["per_event_var_quantiles"]
            print(region, "s=1.0 rms ratio", round(row["rms_ratio"],4), "CI", [round(x,4) for x in row["rms_ratio_ci"]],
                  "trimmed", round(row["trimmed_rms_ratio"],4), "meanstd", round(row["mean_std_ratio"],4),
                  "robust", round(row["robust_ratio"],4), "var q50/q90/q99/max", [round(q[k],6) for k in ("q50","q90","q99","max")])
        if abs(row["scale"]-s) < 1e-6:
            print(region, "at s*: rms", round(row["rms_ratio"],5), [round(x,5) for x in row["rms_ratio_ci"]],
                  "trimmed", round(row["trimmed_rms_ratio"],5), "meanstd", round(row["mean_std_ratio"],5), "robust", round(row["robust_ratio"],5))
# implied scale CI from s=1.0 ratio CI
for region, rows in d["assessment_split2"]["rows"].items():
    for row in rows:
        if abs(row["scale"]-1.0)<1e-9:
            lo, hi = row["rms_ratio_ci"]
            print(region, "implied s CI from ratio CI:", [round(1.0/hi,4), round(1.0/lo,4)])
import numpy as np
j = [r for r in d["assessment_split2"]["rows"]["jpsi"] if abs(r["scale"]-1.0)<1e-9][0]
z = [r for r in d["assessment_split2"]["rows"]["z"] if abs(r["scale"]-1.0)<1e-9][0]
jl, jh = 1.0/j["rms_ratio_ci"][1], 1.0/j["rms_ratio_ci"][0]
zl, zh = 1.0/z["rms_ratio_ci"][1], 1.0/z["rms_ratio_ci"][0]
print("geomean s* CI:", [round(np.sqrt(jl*zl),4), round(np.sqrt(jh*zh),4)])
print("upsilon:", [(round(r["scale"],5), round(r["sigma_over_cms"],5)) for r in d["upsilon_1s_held_out"]])
