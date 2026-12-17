import json, numpy as np
d = json.load(open('probes/2026-11-29_background_layer/bg_joint_K8.json', encoding='utf-8'))
zr = d['Z_raw']['B']
print(type(zr))
if isinstance(zr, dict):
    print(list(zr.keys()))
    for kk, vv in zr.items():
        print(kk, type(vv), (np.array(vv).shape if not isinstance(vv, (int, float)) else vv))