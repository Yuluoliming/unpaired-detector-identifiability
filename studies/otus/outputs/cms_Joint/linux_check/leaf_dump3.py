import json
from pathlib import Path
d = json.loads(Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/kernel_joint_calibration/joint_calibration.json").read_text(encoding="utf-8"))
print("=== I2 joint_calibration.json ===")
for name, conv in d["conventions"].items():
    print(f"  convention {name}: metric={conv['metric']} targets={conv['targets_gev']}")
    print(f"    fit {conv['fit']}")
    for region, e in conv["validation"].items():
        print(f"    {region:10s} ratio_robust {e['ratio_robust']:.4f}  kind={e['kind']}")
c = json.loads(Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/conditional_spread/arms_2026-10-04/conditional_spread.json").read_text(encoding="utf-8"))
print("\n=== P2 conditional spread: top keys ===", list(c.keys())[:14])
arms = c.get("arms") or c.get("checkpoints") or {}
if isinstance(arms, dict):
    for name, a in list(arms.items())[:8]:
        if not isinstance(a, dict): continue
        j = a.get("jpsi") or {}
        claimed = j.get("claim_over_required") or j.get("claim") or {}
        cov = j.get("coverage") or {}
        print(f"  {name[:40]:40s} claim/req={json.dumps(claimed)[:80]} coverage68={json.dumps(cov.get('0.68') if isinstance(cov, dict) else cov)[:60]}")
