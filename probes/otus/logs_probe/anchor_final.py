import json, pathlib
d = json.loads(pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_J_structscale_anchor/history.json").read_text())
print("epochs:", len(d), "final epoch", d[-1].get("global_epoch"))
for row in (d[0], d[len(d)//2], d[-1]):
    ss = (row.get("train") or {}).get("structured_scale")
    tr = row.get("train") or {}
    print("ep", row.get("global_epoch"), "scale", round(ss["decoder"]["values"][0],5) if ss else None,
          "anchor keys sample:", [k for k in tr if "anchor" in str(k).lower()][:6])
last = d[-1].get("train") or {}
print("last train keys:", [k for k in last if "anchor" in str(k).lower()][:12])
print("anchor detail:", json.dumps({k: last[k] for k in last if "anchor" in str(k).lower()})[:800])
