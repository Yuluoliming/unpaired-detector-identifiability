import json
from pathlib import Path
d = json.loads(Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/bench_information/run_j_readout/scorecard/scorecard.json").read_text())
print("keys:", list(d.keys())[:15])
print(json.dumps(d, indent=1)[:2500])
