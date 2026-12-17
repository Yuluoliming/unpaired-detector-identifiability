# -*- coding: utf-8 -*-
"""T8a-r V6 probe: window counts per cell + sha256 throughput (shard 0)."""
import sys, json, time, hashlib, struct
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, r"C:/Users/AhrixMarin/Desktop/otus_program/src")
from otus_fastsim.anchors import cells
from otus_fastsim.truth import embed, rebuild

D = r"D:/otus_program_data/dimuon_anchor/datasets/dimuon_pairs_v1"
t0 = time.time()
d = np.load(D + "/part-0000.npz")
pt1, eta1, phi1 = d["pt1"], d["eta1"], d["phi1"]
pt2, eta2, phi2 = d["pt2"], d["eta2"], d["phi2"]
m = d["m"]; ev = d["event_id"]
n = m.size
print("shard0 n =", n, " load %.1fs" % (time.time()-t0))

t0 = time.time()
a = cells.assign(pt1, eta1, pt2, eta2)
valid = a["valid"]; cell = a["cell"]
print("valid =", int(valid.sum()), "(%.3f%%)  %.1fs" % (100.0*valid.sum()/n, time.time()-t0))
cl, cn = np.unique(cell[valid], return_counts=True)
print("cells present:", dict(zip(cl.tolist(), cn.tolist())))

# sigma tables
u4 = json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a/U4_anchor_fits.json"))
ups = u4["cells"]["ups1s"]
sig_ups = {lab: float(ups[lab]["nominal"]["params"]["sigma_1S"]) for lab in ups}
zsig = {lab: float(u4["cells"][lab]["nominal"]["params"]["sigma"]) for lab in
        ["e0_p3","e0_p4","e1_p3","e1_p4","e2_p3","e2_p4","e3_p3","e3_p4"]}
print("\nups sigma(GeV):", {k: round(v,6) for k,v in sig_ups.items()})
print("z sigma(GeV):", {k: round(v,4) for k,v in zsig.items()})

def counts(region, sig_map, variant):
    spec = embed.SPECS[region] if variant == "nominal" else embed.VARIANT_SPECS[region]
    out = {}
    for (ieta, ipt) in cells.cells_for("z" if region == "z" else "onia"):
        lab = cells.cell_label(ieta, ipt)
        if lab not in sig_map:
            continue
        c = cells.cell_index(ieta, ipt)
        sel = valid & (cell == c)
        if not sel.any():
            continue
        r = embed.classify(m[sel], region, sig_map[lab], variant=variant)
        out[lab] = {"peak": int(r["in_peak"].sum()), "sb": int(r["in_sideband"].sum()), "w": r["sideband_weight"]}
    return out

print("\n--- ups1s nominal ---"); print(json.dumps(counts("ups1s", sig_ups, "nominal"), indent=0))
print("--- ups1s variation ---"); print(json.dumps(counts("ups1s", sig_ups, "variation"), indent=0))
print("--- z nominal ---"); print(json.dumps(counts("z", zsig, "nominal"), indent=0))
print("--- z variation ---"); print(json.dumps(counts("z", zsig, "variation"), indent=0))

# hash throughput on 1e6 valid pairs
idx = np.flatnonzero(valid)[:1000000]
dt = np.dtype([("shard","<i2"),("row","<i4"),("event_id","<i8")])
buf = np.empty(idx.size, dtype=dt)
buf["shard"] = 0; buf["row"] = idx.astype(np.int32); buf["event_id"] = ev[idx]
raw = buf.tobytes()
t0 = time.time()
h = [hashlib.sha256(raw[i*14:(i+1)*14]).digest() for i in range(idx.size)]
print("\nsha256: %d in %.2fs = %.2f us/pair" % (idx.size, time.time()-t0, 1e6*(time.time()-t0)/idx.size))
print("example digest", h[0].hex())
