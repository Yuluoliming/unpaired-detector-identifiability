import json, pathlib
d = json.loads(pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_J_structscale/history.json").read_text())
print("epochs:", len(d))
for row in d:
    ss = (row.get("train") or {}).get("structured_scale")
    if ss: print("epoch", row.get("global_epoch"), "scale", round(ss["decoder"]["values"][0], 5), "train_loss", round(row.get("train_loss") or 0, 4))
