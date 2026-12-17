import json
from pathlib import Path
for f in ["C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/baseline_benchmark.json","C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/same_estimator_rerun.json","C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/paired_bootstrap_table1.json"]:
    d=json.loads(Path(f).read_text())
    print("=====",f,list(d)[:20])
    if "table" in d: print(json.dumps(d["table"],indent=1)[:1800])
