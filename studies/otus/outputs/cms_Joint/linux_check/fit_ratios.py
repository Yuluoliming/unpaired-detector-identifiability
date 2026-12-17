import json
from pathlib import Path
for tag in ("std_E", "std_A", "robust_F"):
    p = Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/kernel_knee_fit") / tag / "knee_fit.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    trial = d["trials"][d["selected"]]
    print(f"=== {tag} (metric {d['conventions'] if 'conventions' in d else trial.get('metric', '?')}) ===")
    print(f"  targets_robust_gev {d.get('targets_robust_gev')}")
    v = trial["validation"]
    for region in ("jpsi", "z", "upsilon1s", "upsilon2s", "upsilon3s"):
        e = v[region]
        print(f"  {region:10s} std {e['std_gev']:.5f}  robust {e['robust_gev']:.5f}  "
              f"ratio_std_vs_E {e['ratio_std_vs_E']:.3f}  ratio_robust {e['ratio_robust']:.3f}")
    print(f"  fit {trial['fit']}")
