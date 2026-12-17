import json
cfg = json.loads(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_J_structscale/config.resolved.json", encoding="utf-8").read())
print("top keys:", list(cfg.keys()))
regions = cfg["regions"]
for name in cfg["region_order"]:
    r = regions[name]
    print("\n==", name, "keys:", list(r.keys()))
    print(json.dumps(r, indent=1)[:1600])
