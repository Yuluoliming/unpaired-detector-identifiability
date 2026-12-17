"""Is the width deficit a systematic, or four arms of noise?

Every closure arm gives a median sigma_sim/sigma_data below 1 (0.921 to 0.976). A
median below 1 is suggestive but not a measurement: it could be the same random draw
seen from four angles. This does three things.

1. Per-cell deviation field: d = sigma_sim/sigma_data - 1, for every arm.
2. Cross-arm consistency: the weighted mean deviation of each arm, and whether the
   arms agree with each other within their own scatter.
3. Shape: does d vary with pT or |eta|? A deficit that grows with eta is the
   signature of an unresolved response slope; a flat one is a scale error.

Run:  python code/ml/width_deficit.py
"""
from __future__ import annotations

import json
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "ml" / "width_deficit.json"
PT_EDGES = np.array([3.5, 5.0, 8.0, 15.0, 40.0, 200.0])
ETA_EDGES = np.array([0.0, 0.6, 1.2, 1.8, 2.4])

ARMS = {
    "delivered v17": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v17_jpsi_only/hist_validation.json",
    "seed 1": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v13_seed1/hist_validation.json",
    "seed 2": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v13_seed2/hist_validation.json",
    "prior truth": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v12_prior_rw/hist_validation.json",
    "held-out data": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v11_split_test/hist_validation.json",
    "held-out prior": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v14_prior_test/hist_validation.json",
    "tail 0.04": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v15_ftail004/hist_validation.json",
    "tail 0.08": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v15_ftail008/hist_validation.json",
}


def rows(path):
    d = json.loads((ROOT / path).read_text(encoding="utf-8"))
    out = []
    for reg in ("jpsi", "psi2s", "ups1s"):
        for r in d["regions"].get(reg, {}).get("rows", []):
            out.append({"region": reg, "ieta": r["ieta"], "ipt": r["ipt"],
                        "ratio": float(r["ratio"])})
    return out


def main() -> int:
    arms = {k: rows(v) for k, v in ARMS.items() if (ROOT / v).exists()}
    print("per-arm width deficit  d = sigma_sim/sigma_data - 1\n")
    print(f"{'arm':18s} {'n':>3s} {'mean d':>9s} {'median d':>9s} {'sd':>7s} {'sem':>7s}")
    summary = {}
    for name, rr in arms.items():
        d = np.array([x["ratio"] - 1 for x in rr])
        sem = float(d.std(ddof=1) / np.sqrt(d.size))
        summary[name] = {"n": int(d.size), "mean": float(d.mean()),
                         "median": float(np.median(d)), "sd": float(d.std(ddof=1)),
                         "sem": sem}
        print(f"{name:18s} {d.size:3d} {d.mean():+9.4f} {np.median(d):+9.4f} "
              f"{d.std(ddof=1):7.4f} {sem:7.4f}")

    # cross-arm consistency: is the spread of the means larger than their errors?
    names = list(summary)
    means = np.array([summary[k]["mean"] for k in names])
    sems = np.array([summary[k]["sem"] for k in names])
    print(f"\ncross-arm: means span {means.min():+.4f} .. {means.max():+.4f} "
          f"({(means.max()-means.min())*100:.1f} pp)")
    print(f"  typical sem {np.median(sems)*100:.2f} pp  -> the span is "
          f"{(means.max()-means.min())/np.median(sems):.1f}x a single arm's error")
    wmean = float(np.sum(means / sems**2) / np.sum(1 / sems**2))
    print(f"  inverse-variance weighted mean d = {wmean:+.4f} "
          f"({wmean*100:+.1f}%), i.e. the simulator is "
          f"{abs(wmean)*100:.1f}% too {'narrow' if wmean < 0 else 'wide'}")

    # shape: pT and |eta| dependence, using the delivered arm
    base = arms["delivered v17"]
    print("\nshape of the deficit (delivered arm)")
    for axis, edges, key in (("pT", PT_EDGES, "ipt"), ("|eta|", ETA_EDGES, "ieta")):
        print(f"  vs {axis}:")
        for i in range(len(edges) - 1):
            v = np.array([x["ratio"] - 1 for x in base if x[key] == i])
            if v.size == 0:
                continue
            print(f"    {edges[i]:5.1f}-{edges[i+1]:6.1f}  n={v.size:2d}  "
                  f"mean d {v.mean():+.3f}  sd {v.std(ddof=1) if v.size > 1 else 0:.3f}")
        keyv = np.array([x[key] for x in base])
        dv = np.array([x["ratio"] - 1 for x in base])
        if np.unique(keyv).size > 1:
            print(f"    corr(d, {axis}) = {np.corrcoef(keyv, dv)[0, 1]:+.2f}")

    # gate A
    flat_mean = float(np.mean(means))
    spread = float(means.max() - means.min())
    gate = ("PASS: the deficit has the same sign and a comparable size in every arm, "
            "so it is a systematic rather than one draw"
            if spread < 0.04 and np.all(means < 0) else
            "FAIL: the arms do not agree on the size of the deficit, so it cannot be "
            "quoted as a single systematic")
    print(f"\nGATE A: {gate}")
    rep = {"arms": summary, "weighted_mean_deficit": wmean,
           "arm_span": spread, "gate_a": gate,
           "per_arm_sem_median": float(np.median(sems))}
    OUT.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
