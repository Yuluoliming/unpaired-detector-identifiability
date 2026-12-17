import json
from pathlib import Path
cfg = json.loads(Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_J_structscale/config.resolved.json").read_text(encoding="utf-8"))
spec = cfg["model"]["decoder_noise_overrides"]["core_sigma_floor_spec"]
s = 0.7405882544649215
off = [round(v*s, 10) for v in spec["linear_offset"]]
slope = [round(v*s, 10) for v in spec["linear_slope"]]
print("shipped offsets:", spec["linear_offset"])
print("shipped slopes:", spec["linear_slope"])
print("scaled offsets:", off)
print("scaled slopes:", slope)
print("other fields:", {k: spec[k] for k in ("eta_bins","knee_pt_gev","tail_ratio","sigma_cap","pt_max_gev","form") if k in spec})
