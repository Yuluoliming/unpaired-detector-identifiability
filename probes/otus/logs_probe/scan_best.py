import json
from pathlib import Path
d = json.loads(Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/bench_information/structured_shape_scan/results.json").read_text())
fam = d["family_scans"]
print("scan families (predicted / verified worst):")
for k,v in fam.items():
    print(f"  {k}: n={v['n_numbers']} pred {100*v['scan_deviation']['worst']:.4f}% verified {100*v['verified_deviation']['worst']:.4f}%")
print("\nfree families:")
for k,v in d["free_in_domain_factors"].items():
    print(f"  {k}: worst {100*v['verified_deviation']['worst']:.4f}%")
print("\nsettings:", d["scan_settings"])
