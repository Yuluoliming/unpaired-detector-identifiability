import json
from pathlib import Path
d = json.loads(Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/bench_information/run_j_readout/scorecard_kneeAmp/scorecard.json").read_text())
print("checkpoints:", list(d["checkpoints"].keys()))
for label, ck in d["checkpoints"].items():
    print("--", label, "keys:", list(ck.keys())[:10], "sections:", [k for k in ck if k in ("C","R","E","A","B","D")])
    R = ck.get("R")
    if R: print("   R regions:", list(R.keys()))
