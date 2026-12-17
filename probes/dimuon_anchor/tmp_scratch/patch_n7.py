# -*- coding: utf-8 -*-
import json
from pathlib import Path
import yaml
ROOT=Path.cwd()
q=json.loads((ROOT/"tmp"/"n7_q.json").read_text(encoding="utf-8"))
q["network_soft_median"]["source"]={
  "kind":"json",
  "file":"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/same_estimator_rerun.json",
  "path":["benchmark_table","network_soft","out_of_sample","median_abs_log"],
}
(ROOT/"tmp"/"n7_q.json").write_text(json.dumps(q,indent=1,ensure_ascii=False),encoding="utf-8")
p=ROOT/"docs"/"paper_numbers"/"number_map.yaml"
d=yaml.safe_load(p.read_text(encoding="utf-8"))
d["quantities"]["network_soft_median"]["source"]=q["network_soft_median"]["source"]
p.write_text(yaml.safe_dump(d,allow_unicode=True,sort_keys=False,width=200),encoding="utf-8")
print("patched")
