import json, os
p = r"D:/otus_program_data/otus_fastsim/priors/fsr_v2/manifest_z_qedoff.json"
d = json.load(open(p, encoding="utf-8"))
print(json.dumps({k: v for k, v in d.items() if k not in ("settings_text",)}, indent=2)[:5000])
