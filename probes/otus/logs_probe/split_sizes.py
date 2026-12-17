import sys
from pathlib import Path
import numpy as np
REPO = Path(".").resolve()
for d in ("scripts","scripts_joint","scripts_sota","C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_joint/upsilon","C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts/paired"):
    sys.path.insert(0, str(REPO / d))
import json
import structured_width_ladder as ladder
model, ck, cfg = ladder.load_frozen_model("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_J_structscale/best_model.pt", __import__("torch").device("cpu"))
res = ladder.resolve_joint_config(cfg)
arrays,_,_,_ = ladder.load_joint_regions(res, num_samples=None, use_cache=True, log=lambda m: None)
for region in ("jpsi","z"):
    print(region, {k: v.shape for k,v in arrays[region].items()})
