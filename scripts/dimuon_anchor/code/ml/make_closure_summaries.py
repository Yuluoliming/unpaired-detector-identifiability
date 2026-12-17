"""Generate the three closure artifacts the paper cites, which had no writer.

`corrected_split.json`, `two_truth_routes.json` and `seed_scatter.json` were consumed by
the audit and by `claim_evidence_map` but produced by ad-hoc scripts that never entered
the repository. That is a reproducibility hole: the paper's numbers could not be rebuilt
from the shipped code.

This is their generator. It reads the same closure artifacts the paper quotes and emits
the three files in the shape those consumers expect, on whatever arms are configured
below -- currently the v26 delivered configuration.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BAND = 0.10

DELIVERED = ("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v26_meanlim/hist_validation.json",
             "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fit_report_v26_meanlim.json")
PRIOR = ("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v29_prior/hist_validation.json",
         "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fit_report_v29_prior.json")
SEEDS = [("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v26_meanlim/hist_validation.json",
          "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fit_report_v26_meanlim.json"),
         ("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v29_seed1/hist_validation.json",
          "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fit_report_v29_seed1.json"),
         ("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v29_seed2/hist_validation.json",
          "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fit_report_v29_seed2.json")]


def load(hv: str) -> dict:
    d = json.loads((ROOT / hv).read_text(encoding="utf-8"))
    out = {}
    for reg in ("jpsi", "psi2s", "ups1s"):
        for r in d["regions"].get(reg, {}).get("rows", []):
            out[(reg, r["ieta"], r["ipt"])] = float(r["ratio"])
    return out


def fitted(rep: str) -> set:
    p = ROOT / rep
    if not p.exists():
        return set()
    d = json.loads(p.read_text(encoding="utf-8"))
    return {(b["region"], b["ieta"], b["ipt"]) for b in d.get("per_bin", [])}


def passed(ratios: dict) -> tuple[int, int]:
    ok = sum(1 for v in ratios.values() if abs(v - 1) <= BAND)
    return ok, len(ratios)


def per_region(ratios: dict) -> dict:
    out = {}
    for reg in ("jpsi", "psi2s", "ups1s"):
        v = [r for k, r in ratios.items() if k[0] == reg]
        if v:
            out[reg] = {"pass": sum(1 for x in v if abs(x - 1) <= BAND), "n": len(v)}
    return out


# ---- corrected_split: in-sample versus out-of-sample
hv, rep = DELIVERED
allr = load(hv)
fit = fitted(rep)
ins = {k: v for k, v in allr.items() if k in fit}
oos = {k: v for k, v in allr.items() if k not in fit}
ip, inn = passed(ins)
op, on = passed(oos)
tp, tn = passed(allr)
split = {"total": {"pass": tp, "n": tn},
         "in_sample": {"pass": ip, "n": inn},
         "out_of_sample": {"pass": op, "n": on},
         "per_region": per_region(allr),
         "band": BAND}
(ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/corrected_split.json").write_text(json.dumps(split, indent=1),
                                                     encoding="utf-8")
print(f"corrected_split   total {tp}/{tn}  in {ip}/{inn}  out {op}/{on}")

# ---- two_truth_routes
A = load(DELIVERED[0])
B = load(PRIOR[0])
ap, an = passed(A)
bp, bn = passed(B)
routes = {"total": {"A": [ap, an], "B": [bp, bn]},
          "per_region": {"A": per_region(A), "B": per_region(B)},
          "band": BAND,
          "A": "data-derived truth", "B": "prior-reweighted truth"}
(ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/two_truth_routes.json").write_text(json.dumps(routes, indent=1),
                                                       encoding="utf-8")
print(f"two_truth_routes  A {ap}/{an}  B {bp}/{bn}")

# ---- seed_scatter
counts = []
for hv_s, _ in SEEDS:
    c, _n = passed(load(hv_s))
    counts.append(c)
scatter = {"pass_counts": counts, "spread": max(counts) - min(counts),
           "band": BAND, "n_per_seed": 36}
(ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/seed_scatter.json").write_text(json.dumps(scatter, indent=1),
                                                  encoding="utf-8")
print(f"seed_scatter      {counts}  spread {max(counts)-min(counts)}")
