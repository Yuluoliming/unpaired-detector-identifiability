import json
from pathlib import Path
for run in ["Run_H_kneeAmp","Run_H_kneeAmpTrain","Run_H_kneeAmpStd180","Run_H_kneeAmpStruct180"]:
    h=Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint")/run/"history.json"
    rows=json.loads(h.read_text())
    secs=[r.get("seconds") for r in rows if isinstance(r,dict)]
    ev=[r.get("eval_loss") for r in rows if isinstance(r,dict)]
    print(run,"epochs",len(rows),"sum_seconds",round(sum(s for s in secs if s),1),"hours",round(sum(s for s in secs if s)/3600,2))
