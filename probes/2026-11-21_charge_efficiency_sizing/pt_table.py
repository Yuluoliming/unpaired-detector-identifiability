# Probe: where the muons of J/psi, Upsilon and Z pairs sit in pT.  The table is symmetrised on purpose
# (cell (i, j) and (j, i) averaged): the difference between the charges is the quantity to be measured.
import glob, json, os, sys
import numpy as np
PAIRS = r"D:\otus_program_data\dimuon_anchor\datasets\dimuon_pairs_v1"
WIN = {"jpsi": (2.9, 3.3), "upsilon": (9.0, 10.6), "z": (70.0, 110.0)}
EDGES = [0, 4, 6, 8, 10, 13, 17, 20, 25, 35, 50, 1e9]
acc = {k: {"pp": [], "pn": [], "ep": [], "en": []} for k in WIN}
keys = None
for p in sorted(glob.glob(os.path.join(PAIRS, "part-*.npz"))):
    with np.load(p) as z:
        keys = z.files
        m, two = z["m"], z["nMuon"] == 2
        first = z["q1"] > 0
        opp = z["q1"] * z["q2"] < 0 if "q2" in z.files else np.ones_like(two)
        for k, (lo, hi) in WIN.items():
            s = (m > lo) & (m < hi) & two & opp
            acc[k]["pp"].append(np.where(first, z["pt1"], z["pt2"])[s]); acc[k]["pn"].append(np.where(first, z["pt2"], z["pt1"])[s])
            acc[k]["ep"].append(np.where(first, z["eta1"], z["eta2"])[s]); acc[k]["en"].append(np.where(first, z["eta2"], z["eta1"])[s])
out = {"keys": keys, "edges": EDGES[:-1]}
for k in WIN:
    pp, pn = np.concatenate(acc[k]["pp"]).astype(float), np.concatenate(acc[k]["pn"]).astype(float)
    h = np.histogram2d(pp, pn, bins=[EDGES, EDGES])[0]
    h = 0.5 * (h + h.T) / h.sum()
    lo, hi = np.minimum(pp, pn), np.maximum(pp, pn)
    out[k] = {"n": int(pp.size), "table_percent": np.round(100 * h, 2).tolist(),
              "lower_pt_quantiles_1_10_50_90": np.percentile(lo, (1, 10, 50, 90)).round(2).tolist(),
              "higher_pt_quantiles_1_10_50_90": np.percentile(hi, (1, 10, 50, 90)).round(2).tolist(),
              "share_both_above": {str(c): round(float((lo > c).mean()), 4) for c in (4, 8, 10, 17, 20, 25)},
              "share_higher_above_17_and_lower_above_8": round(float(((hi > 17) & (lo > 8)).mean()), 4),
              "sd_of_u_in_d_units_per_pair": {str(c): round(float((1 / pp - 1 / pn)[lo > c].std() * 22.5), 4) for c in (0, 20)}}
print(json.dumps(out))
