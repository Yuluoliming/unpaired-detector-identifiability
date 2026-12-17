import json
import os

import numpy as np

ROOT = r"D:\otus_program_data\tmrev_kit\inputs"
for line in ["psi2S", "Y1S", "Y2S", "Y3S"]:
    m = json.load(open(os.path.join(ROOT, line, "manifest.json")))
    rmin = np.inf
    rmin_part = None
    cminus2 = 0
    maxabs_gt = 0.0
    for p in m["parts"]:
        z = np.load(os.path.join(ROOT, line, p["file"]))
        r = z["r"]
        v = float(r.min())
        if v < rmin:
            rmin = v
            rmin_part = p["file"]
        cminus2 += int(np.count_nonzero(r == -2.0))
        maxabs_gt = max(maxabs_gt, float(np.max(np.abs(z["gpt"] - z["pt"].astype(np.float64)))))
        del z, r
    print(line, "rmin", rmin, "in", rmin_part, "count r==-2", cminus2,
          "max|gpt-pt|", maxabs_gt)
