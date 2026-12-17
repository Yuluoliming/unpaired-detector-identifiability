import json, pathlib
d = json.loads(pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_J_structscale/history.json").read_text())
print("epochs", len(d), "last", d[-1].get("global_epoch"))
ss = (d[-1].get("train") or {}).get("structured_scale")
print("scale:", ss and ss["decoder"]["values"])
