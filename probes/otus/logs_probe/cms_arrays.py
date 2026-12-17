import sys, json
from pathlib import Path
import numpy as np
REPO = Path(".").resolve()
for d in ("scripts", "scripts_joint", "scripts_sota", "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts/paired"):
    sys.path.insert(0, str(REPO / d))
from joint_data import load_joint_regions
cfg = json.loads((REPO / "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_H_kneeAmp/config.resolved.json").read_text(encoding="utf-8"))
print("regions:", cfg.get("region_order"))
arr, info, rcfg, pair = load_joint_regions(cfg, num_samples=20000, use_cache=True, log=lambda m: None)
for name in cfg["region_order"]:
    a = arr[name]
    print(name, {k: (v.shape if hasattr(v, "shape") else v) for k, v in a.items()})
    print("  x_test mean/std per coord:", np.round(a["x_test"].mean(0), 3), np.round(a["x_test"].std(0), 3))
    print("  z_test mean/std per coord:", np.round(a["z_test"].mean(0), 3), np.round(a["z_test"].std(0), 3))
