import json
from pathlib import Path
p = Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/bench_information/run_j_readout/scorecard")
files = list(p.glob("*.json"))
print("files:", [f.name for f in files])
for f in files:
    if f.name == "scorecard.csv": continue
    d = json.loads(f.read_text())
    txt = json.dumps(d)
    for key in ("within_z", "within-z", "ratio", "jpsi", "z"):
        pass
    # print compact summary
    def walk(o, prefix=""):
        if isinstance(o, dict):
            for k, v in o.items():
                if isinstance(v, (int, float, str)) and any(s in prefix.lower() for s in ("within","ratio","width","required","gauge","rms")):
                    print(prefix + "/" + str(k), "=", v)
                elif isinstance(v, dict):
                    walk(v, prefix + "/" + str(k))
    walk(d)
