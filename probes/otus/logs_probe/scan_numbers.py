import json
from pathlib import Path
d = json.loads(Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/structured_shape_scan/results.json").read_text())
print("families:")
for k,v in d["family_scans"].items():
    print(f"  {k}: n_numbers={v['n_numbers']} scan_worst={100*v['scan_deviation']['worst']:.4f}% verified_worst={100*v['verified_deviation']['worst']:.4f}%")
print("\nfree:")
for k,v in d["free_in_domain_factors"].items():
    print(f"  {k}: worst={100*v['verified_deviation']['worst']:.4f}%")
print("\nsettings:", json.dumps(d.get("scan_settings"), indent=1))
print("\ntargets:", {k: round(v*1e3,4) for k,v in d["targets_gev"].items()})
