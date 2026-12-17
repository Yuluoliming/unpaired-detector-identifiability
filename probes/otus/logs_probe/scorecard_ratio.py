import json
from pathlib import Path
d = json.loads(Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/bench_information/run_j_readout/scorecard/scorecard.json").read_text())
def find(o, key, path=""):
    if isinstance(o, dict):
        for k, v in o.items():
            if "within" in str(k).lower() and "ratio" in str(k).lower():
                print(path + "/" + str(k), "=", v)
            find(v, key, path + "/" + str(k))
    elif isinstance(o, list):
        for i, v in enumerate(o[:2]):
            find(v, key, path + f"[{i}]")
find(d, None)
