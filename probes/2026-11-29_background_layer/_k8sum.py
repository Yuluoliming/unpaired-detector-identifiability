import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(os.path.join(HERE, "bg_joint_K8.json")))
for res in ("Z", "J"):
    if res not in d:
        continue
    print("==", res, "T=", d[res].get("T"), "cells", d[res].get("cells"))
    for mode, blk in d[res].items():
        if not isinstance(blk, dict) or mode in ("cells", "T"):
            continue
        print("  mode", mode, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in blk.items()})
