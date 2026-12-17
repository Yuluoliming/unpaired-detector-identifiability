import json
from pathlib import Path
d = json.loads(Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/bench_information/run_j_readout/scorecard/scorecard.json").read_text())
bm = d["checkpoints"]["best_model"]
print("best_model sections:", list(bm.keys()))
for section in bm:
    if section in ("R",):
        print(json.dumps(bm[section], indent=1)[:1500])
