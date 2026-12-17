"""Independent QC of the six K4 biased priors (Lead).
Recomputes what the manifests claim, from the npz itself, and reports mismatches.
"""
import hashlib, json, os, sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "D:/otus_program_data/otus_fastsim/priors/biased_v1")
STATES = [("jpsi", 443), ("psi2s", 100443), ("ups1s", 553)]
ETA_EDGES = [0.0, 0.6, 1.2, 1.8, 2.4]
PT_EDGES = [3.5, 5.0, 8.0, 15.0, 40.0, 200.0]
WINDOW = {443: (2.60, 3.55), 100443: (3.50, 4.05), 553: (9.10, 9.86)}
MU_PT_MIN, MU_ETA_MAX = 3.5, 2.4


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def cells(abseta, apt):
    ie = np.searchsorted(ETA_EDGES, abseta, side="right") - 1
    ip = np.searchsorted(PT_EDGES, apt, side="right") - 1
    ie = np.clip(ie, 0, len(ETA_EDGES) - 2)
    ip = np.clip(ip, 0, len(PT_EDGES) - 2)
    return ie * (len(PT_EDGES) - 1) + ip


def main(suffix=""):
    bad = 0
    for state, sid in STATES:
        for sub in ("nofsr", "fsr"):
            stem = f"{state}_{sub}_biased_v1{suffix}"
            npz = os.path.join(OUT, stem + ".npz")
            if not os.path.isfile(npz):
                print("%-26s MISSING (skipped)" % stem)
                continue
            man = json.load(open(os.path.join(OUT, stem + "_manifest.json")))
            bat = json.load(open(os.path.join(OUT, stem + "_batches.json")))
            d = np.load(npz)
            n = d["m"].size
            probs = []
            if sha256(npz) != man["npz"]["sha256"]:
                probs.append("sha256 mismatch")
            bsum = sum(b["stored"] for b in bat["batches"])
            if bsum != n:
                probs.append(f"rows {n} != sum(stored) {bsum}")
            if abs(float(d["weight"].sum()) - man["production"]["sumw_stored"]) > 1e-6 * max(1.0, abs(man["production"]["sumw_stored"])):
                probs.append("sumw mismatch")
            for c in ("m", "pt", "y", "pt1", "eta1", "phi1", "q1", "pt2", "eta2", "phi2", "q2", "weight"):
                if not np.all(np.isfinite(d[c])):
                    probs.append("non-finite " + c)
                if f"{state}__{c}" not in d.files:
                    probs.append("missing prefixed key " + c)
            if np.any(d["q1"] * d["q2"] != -1):
                probs.append("q1*q2 != -1")
            # independent anchor-window N_eff
            lo, hi = WINDOW[sid]
            sel = ((d["pt1"] > MU_PT_MIN) & (np.abs(d["eta1"]) < MU_ETA_MAX) &
                   (d["pt2"] > MU_PT_MIN) & (np.abs(d["eta2"]) < MU_ETA_MAX) &
                   (d["m"] > lo) & (d["m"] < hi))
            w = d["weight"][sel]
            c = cells(0.5 * (np.abs(d["eta1"][sel]) + np.abs(d["eta2"][sel])),
                      0.5 * (d["pt1"][sel] + d["pt2"][sel]))
            neff = np.zeros(20)
            for k in range(20):
                wk = w[c == k]
                if wk.size:
                    neff[k] = wk.sum() ** 2 / (wk ** 2).sum()
            claimed = np.array(man["anchor_window"]["neff_per_cell_16"])
            n16 = np.array([neff[i * 5 + j] for i in range(4) for j in (1, 2, 3, 4)])
            if n16.size != claimed.size or np.max(np.abs(n16 - claimed)) > 1e-6 * max(1.0, claimed.max()):
                probs.append("neff16 mismatch (recomputed vs manifest)")
            print(("%-26s rows %8d  sumw %10.1f  neff16_min %8.2f  " % (stem, n, d["weight"].sum(), n16.min())
                   + ("OK" if not probs else "FAIL: " + "; ".join(probs))))
            bad += len(probs)
    print("PROBLEMS", bad)
    return bad


if __name__ == "__main__":
    sys.exit(0 if main(sys.argv[1] if len(sys.argv) > 1 else "") == 0 else 1)
