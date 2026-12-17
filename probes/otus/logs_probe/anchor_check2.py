import json, pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_J_structscale_anchor/history.json")
d = json.loads(p.read_text()); print("epochs", len(d), "last", d[-1].get("global_epoch"))
for row in d[-5:]:
    ss = (row.get("train") or {}).get("structured_scale")
    anchor = (row.get("train") or {}).get("width_anchor") or row.get("width_anchor")
    print("ep", row.get("global_epoch"), "scale", ss and round(ss["decoder"]["values"][0],5), "anchor", json.dumps(anchor)[:200] if anchor else None)
