"""T4c K3: analyse the pilot runs and apply the documented selection rule.

Selection rule (task book K3): among the 3-5 bias parameter sets tried for each
resonance, choose the one that maximises  min_over_16_cells(N_eff) / CPU_second.
Ties: the weaker bias (smaller weight dispersion) wins.

Documented deviation: if the 16-cell minimum is zero for every candidate (the
pbarT 40-200 GeV row cannot be populated at any tried bias), the same rule is
applied to the 12 training cells (pbarT < 40 GeV).  Both minima are written to the
JSON, and the deviation is stated in docs/T4c_STATUS.md.
"""
import csv, json, math, os, re, sys
import numpy as np

ETA_EDGES = [0.0, 0.6, 1.2, 1.8, 2.4]
PT_EDGES = [3.5, 5.0, 8.0, 15.0, 40.0, 200.0]
WINDOW = {443: (2.60, 3.55), 100443: (3.50, 4.05), 553: (9.10, 9.86)}
MU_PT_MIN, MU_ETA_MAX = 3.5, 2.4          # anchor acceptance, measure_anchor.py:47-48
PILOT_DIR = "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t4c_k3_pilot"


def load_rows(path):
    """Read one pilot CSV.  Rows that are not completely written (the last line of
    a still-running run, or a partial flush) are skipped and counted."""
    keys = ("m", "pt", "pt1", "eta1", "pt2", "eta2", "weight")
    data = {k: [] for k in keys}
    n_bad = 0
    with open(path, newline="") as fh:
        r = csv.reader(fh)
        header = next(r)
        idx = {k: i for i, k in enumerate(header)}
        for row in r:
            if len(row) != len(header):
                n_bad += 1
                continue
            try:
                vals = [float(row[idx[k]]) for k in keys]
            except ValueError:
                n_bad += 1
                continue
            for k, v in zip(keys, vals):
                data[k].append(v)
    out = {k: np.array(v, dtype=float) for k, v in data.items()}
    out["_n_bad_rows"] = n_bad
    return out


def cells(d):
    abseta = 0.5 * (np.abs(d["eta1"]) + np.abs(d["eta2"]))
    apt = 0.5 * (d["pt1"] + d["pt2"])
    ie = np.clip(np.searchsorted(ETA_EDGES, abseta, side="right") - 1, 0, len(ETA_EDGES) - 2)
    ip = np.clip(np.searchsorted(PT_EDGES, apt, side="right") - 1, 0, len(PT_EDGES) - 2)
    return ie * 5 + ip


def analyse(state, path, wall_s):
    d = load_rows(path)
    m = d["m"]
    lo, hi = WINDOW[state]
    sel = (d["pt1"] > MU_PT_MIN) & (np.abs(d["eta1"]) < MU_ETA_MAX) & \
          (d["pt2"] > MU_PT_MIN) & (np.abs(d["eta2"]) < MU_ETA_MAX) & \
          (m > lo) & (m < hi)
    w = d["weight"][sel]
    c = cells({k: v[sel] for k, v in d.items() if isinstance(v, np.ndarray)})
    neff = np.zeros(20)
    n = np.zeros(20, dtype=int)
    for k in range(20):
        wk = w[c == k]
        if wk.size:
            n[k] = wk.size
            neff[k] = wk.sum() ** 2 / (wk ** 2).sum()
    # 16 anchor cells = ieta 0-3 x ipt 1-4 (pbarT 5-200 GeV); ipt=0 (3.5-5 GeV) is not
    # part of the anchor set.  12 training cells = ieta 0-3 x ipt 1-3 (5-40 GeV),
    # matching T4b G4 ("12 个训练格（5<pT<40，ieta 0–3 × ipt 1–3）").
    cells16 = [neff[i * 5 + j] for i in range(4) for j in (1, 2, 3, 4)]
    train12 = [neff[i * 5 + j] for i in range(4) for j in (1, 2, 3)]
    min16 = float(min(cells16))
    min12 = float(min(train12))
    # weighted quantiles of pair pT inside the anchor acceptance (diagnostic)
    wsum = w.sum()
    order = np.argsort(d["pt"][sel])
    cw = np.cumsum(w[order]) / wsum
    qs = {}
    for q in (0.1, 0.5, 0.9):
        i = int(np.searchsorted(cw, q))
        qs[str(q)] = float(d["pt"][sel][order][min(i, order.size - 1)])
    return {
        "n_stored": int(len(m)), "n_bad_rows": int(d["_n_bad_rows"]),
        "n_anchor_window": int(sel.sum()),
        "sum_w": float(wsum),
        "sum_w2": float((w ** 2).sum()),
        "neff_total": float(wsum ** 2 / (w ** 2).sum()) if wsum > 0 else 0.0,
        "neff_min_16": min16, "neff_min_12": min12,
        "neff_per_cell": [float(x) for x in neff],
        "n_per_cell": [int(x) for x in n],
        "neff_split_ok": sum(1 for x in cells16 if x >= 1e4),
        "neff_train12": [float(x) for x in train12],
        "wall_s": float(wall_s),
        "min16_per_cpu_s": min16 / wall_s, "min12_per_cpu_s": min12 / wall_s,
        "weighted_pt_quantiles": qs,
        "weight_median": float(np.median(w)) if w.size else 0.0,
        "weight_max": float(w.max()) if w.size else 0.0,
        "weight_min": float(w.min()) if w.size else 0.0,
    }


def main():
    timings = {}
    tpath = os.path.join(PILOT_DIR, "timings.txt")
    if os.path.exists(tpath):
        for line in open(tpath):
            p = line.split()
            if len(p) == 3:
                timings[(int(p[0]), p[1])] = float(p[2])
    out = {"task": "T4c K3", "rule": "min N_eff / CPU second, 16 anchor cells",
           "deviation": "if min16 == 0 for all candidates, use min over the 12 training cells",
           "pilot_dir": PILOT_DIR, "n_events_per_run": 20000, "qed": 0,
           "acceptance": {"mu_pt_min": MU_PT_MIN, "mu_abs_eta_max": MU_ETA_MAX,
                          "eta_edges": ETA_EDGES, "pt_edges": PT_EDGES,
                          "note": "abseta=0.5(|eta1|+|eta2|), apt=0.5(pt1+pt2), searchsorted side=right then clip (measure_anchor.py:220-225)"},
           "resonances": {}}
    for state in (443, 100443, 553):
        runs = {}
        for fn in sorted(os.listdir(PILOT_DIR)):
            mm = re.fullmatch(r"gen_(\d+)_(.+)\.csv", fn)
            if not mm or int(mm.group(1)) != state:
                continue
            tag = mm.group(2)
            mm2 = re.fullmatch(r"pow(\d+)_ref(\d+)", tag)
            pow_, ref = (int(mm2.group(1)), int(mm2.group(2))) if mm2 else (0, 0)
            wall = timings.get((state, tag))
            if wall is None:
                print("missing timing for", state, tag)
                continue
            r = analyse(state, os.path.join(PILOT_DIR, fn), wall)
            r["bias_pow"] = pow_
            r["bias_ref"] = ref
            r["csv"] = os.path.join(PILOT_DIR, fn)
            runs[tag] = r
        # selection
        cand = [t for t in runs if runs[t]["bias_pow"] > 0]
        best16 = max(cand, key=lambda t: (runs[t]["min16_per_cpu_s"], -runs[t]["weight_max"]))
        best12 = max(cand, key=lambda t: (runs[t]["min12_per_cpu_s"], -runs[t]["weight_max"]))
        chosen = best16 if runs[best16]["min16_per_cpu_s"] > 0 else best12
        out["resonances"][str(state)] = {
            "runs": runs,
            "best_by_min16": best16, "best_by_min12": best12,
            "chosen": chosen, "chosen_rule": "min16" if runs[best16]["min16_per_cpu_s"] > 0 else "min12",
            "chosen_pow": runs[chosen]["bias_pow"], "chosen_ref": runs[chosen]["bias_ref"],
        }
    os.makedirs("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4c", exist_ok=True)
    with open("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4c/K3_pilot.json", "w") as fh:
        json.dump(out, fh, indent=1, sort_keys=True)
    # console table
    print("state  tag              pow ref  stored  accwin  min16  min12  N16/cpu_s  N12/cpu_s  wall_s")
    for st, blk in out["resonances"].items():
        for tag, r in blk["runs"].items():
            print("%-6s %-16s %3d %3d %7d %7d %6.1f %6.1f %10.3e %10.3e %7.1f" % (
                st, tag, r["bias_pow"], r["bias_ref"], r["n_stored"], r["n_anchor_window"],
                r["neff_min_16"], r["neff_min_12"], r["min16_per_cpu_s"], r["min12_per_cpu_s"], r["wall_s"]))
        print("  chosen:", blk["chosen"], "rule:", blk["chosen_rule"])


if __name__ == "__main__":
    main()
