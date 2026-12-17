import json, pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_J_structscale_paired/history.json")
d = json.loads(p.read_text()); print("epochs", len(d), "last", d[-1].get("global_epoch"))
tr = d[-1].get("train") or {}
ss = tr.get("structured_scale"); print("scale:", ss and [round(v,4) for v in ss["decoder"]["values"]])
