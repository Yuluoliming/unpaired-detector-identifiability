# -*- coding: utf-8 -*-
import sys, json, hashlib, numpy as np
sys.stdout.reconfigure(encoding='utf-8')
p = r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t8a_r_v6/test_out/ups1s/e0_p2__nominal.npz"
with np.load(p) as d:
    print("fields", sorted(d.files))
    print("n", d["cell"].size, "cell uniq", np.unique(d["cell"]))
    for k in d.files:
        print(" ", k, d[k].dtype, d[k].shape)
    w = d["weight"]
    print("weight uniq head", np.unique(w)[:5], "n(+1)", int(np.sum(w == 1.0)))
    ID = np.dtype([("shard", "<i2"), ("row", "<i4"), ("event_id", "<i8")])
    n = min(20, d["cell"].size)
    got = []
    for i in range(n):
        b = np.zeros(1, dtype=ID)
        b["shard"] = d["shard"][i]; b["row"] = d["row"][i]; b["event_id"] = d["event_id"][i]
        got.append(hashlib.sha256(b.tobytes()).hexdigest())
    print("monotone first", n, ":", all(got[i] < got[i + 1] for i in range(n - 1)))
    print("first digests", [g[:12] for g in got[:3]])
    print("first 3000 all 1:", bool(np.all(w[:3000] == 1.0)), "rest uniq", np.unique(np.round(w[3000:], 6))[:5])
    mu = 0.1056583755
    def four(pt, eta, phi):
        px = pt * np.cos(phi); py = pt * np.sin(phi); pz = pt * np.sinh(eta)
        return px, py, pz, np.sqrt(px * px + py * py + pz * pz + mu * mu)
    a1 = four(d["pt1"].astype(float), d["eta1"].astype(float), d["phi1"].astype(float))
    a2 = four(d["pt2"].astype(float), d["eta2"].astype(float), d["phi2"].astype(float))
    e = a1[3] + a2[3]; px = a1[0] + a2[0]; py = a1[1] + a2[1]; pz = a1[2] + a2[2]
    m = np.sqrt(np.clip(e * e - px * px - py * py - pz * pz, 0, None))
    print("rebuilt m: min %.6f max %.6f  target 9.46030" % (m.min(), m.max()))
    print("pt1", float(d["pt1"].min()), float(d["pt1"].max()), "eta1", float(d["eta1"].min()), float(d["eta1"].max()))
man = json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t8a_r_v6/test_out/manifest_ups1s.json", encoding="utf-8"))
print("status", man["status"], "usable", man["cells_usable"], "total", man["cells_total"], "blocked", list(man["blocked_cells"]))
print("cell e0_p2 nominal:", json.dumps(man["cells"]["e0_p2"]["nominal"], ensure_ascii=False)[:500])
print("totals nominal:", json.dumps(man["totals"]["nominal"], ensure_ascii=False))
print("sigma_src:", json.dumps(man["sigma_source"], ensure_ascii=False)[:300])
