import json, pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_J_structscale_paired/history.json")
if p.exists():
    d = json.loads(p.read_text()); print("paired epochs", len(d), "last", d[-1].get("global_epoch"))
    tr = d[-1].get("train") or {}
    ss = tr.get("structured_scale"); print("scale:", ss and ss["decoder"]["values"])
    print("paired keys:", [k for k in tr if "paired" in str(k).lower()][:8])
    print("paired values:", {k: tr[k] for k in tr if "paired" in str(k).lower() and isinstance(tr[k], (int,float))})
