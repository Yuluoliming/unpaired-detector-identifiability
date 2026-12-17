import json
from pathlib import Path
def load(p):
    p = Path(p)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

sc = load("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/scorecard/Run_H_kneeKernel/scorecard.json")
print("=== scorecard.json top keys:", list(sc.keys()))
arms = sc.get("arms") or sc.get("checkpoints") or {}
k0 = list(arms.keys())[0] if isinstance(arms, dict) else None
print("=== one arm:", k0)
print(json.dumps(arms[k0], indent=1)[:1500])
