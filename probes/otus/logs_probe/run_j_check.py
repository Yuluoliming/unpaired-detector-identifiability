import json, pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_J_structscale/history.json")
if p.exists():
    d = json.loads(p.read_text()); print("epochs", len(d), "last", d[-1].get("global_epoch"), "train_loss", d[-1].get("train_loss"))
    ss = (d[-1].get("train") or {}).get("structured_scale")
    print("structured_scale:", json.dumps(ss)[:300] if ss else None)
