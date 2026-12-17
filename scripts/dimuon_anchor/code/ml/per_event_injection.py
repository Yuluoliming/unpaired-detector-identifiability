"""Does a per-event angular fit recover an injected sigma_phi through the chain?

The mass-spectrum closure is not the only channel. A per-event fit to the angular
residual c = phi_obs - phi_truth has statistical precision ~sigma_phi/sqrt(2N),
two orders of magnitude better than a cell-width fit on 20k events. The catch is
that on this data set the truth is rebuilt from the same observed pair at the PDG
mass, so the residual contains a projection term. This script injects a known c,
rebuilds the truth exactly as the real analysis does, and checks whether the
rebuilt-truth residual tracks the injected value.

A flat recovered value across a factor-ten change in the injected c means the
per-event channel is measuring the projection, not the detector; a proportional
recovery means the channel can be calibrated by injection and then used.

Run: python code/ml/per_event_injection.py
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

from ml.injection_chain import inject, truth_from_pairs  # noqa: E402
from ml.validate_hist import load_kinematics  # noqa: E402
from otus_core import RESONANCES, kin_from_muons, rebuild_at_mass_4vec, wrap_phi  # noqa: E402

M0 = RESONANCES["jpsi"].mass
N = 20000
SIGMAS = (1e-4, 3e-4, 1e-3)


def fit_sigma(x):
    x = np.asarray(x, float)
    s = float(np.sqrt(np.mean(x ** 2)))
    return s, float(s / np.sqrt(2 * x.size))


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=N)
    ap.add_argument("--truth-seed", type=int, default=2026)
    ap.add_argument("--inj-seed", type=int, default=7000)
    ap.add_argument("--out", default="C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/per_event_injection.json")
    args = ap.parse_args()
    kin = load_kinematics(M0 - 0.15, M0 + 0.15, cap=args.n, split="all")
    truth = truth_from_pairs(kin["pt1"], kin["eta1"], kin["phi1"],
                             kin["pt2"], kin["eta2"], kin["phi2"], M0, "cpu")
    n = min(args.n, truth.n)
    # fixed pair sample: same truth events for every injected value
    rng = np.random.default_rng(args.truth_seed)
    idx = rng.choice(truth.n, n, replace=False)
    truth_true = type("T", (), {})()
    truth_true.mass = M0
    truth_true.n = n
    for tag in ("1", "2"):
        for col in ("pt", "eta", "phi"):
            setattr(truth_true, f"{col}{tag}", getattr(truth, f"{col}{tag}")[idx])
    truth_true.q = {"1": truth.q["1"][idx], "2": truth.q["2"][idx]}

    rows = []
    for c in SIGMAS:
        d = inject(truth_true, c, np.random.default_rng(args.inj_seed))
        t1, t2 = rebuild_at_mass_4vec(
            d["pt1"], d["eta1"], d["phi1"], d["pt2"], d["eta2"], d["phi2"], M0)
        k1, k2 = kin_from_muons(t1), kin_from_muons(t2)
        # what the analysis can compute: rebuilt truth minus observed
        c_rebuilt = wrap_phi(k1["phi"] - d["phi1"])
        b_rebuilt = k1["eta"] - d["eta1"]
        # what injection knows but the real data does not: injected truth minus pseudo
        c_known = wrap_phi(d["phi1"] - truth_true.phi1.cpu().numpy())
        s_r, e_r = fit_sigma(c_rebuilt)
        s_k, e_k = fit_sigma(c_known)
        rows.append({
            "sigma_phi_injected": c,
            "known_truth_residual_rms": s_k,
            "known_truth_residual_unc": e_k,
            "rebuilt_truth_residual_rms": s_r,
            "rebuilt_truth_residual_unc": e_r,
            "rebuilt_over_injected": s_r / c,
            "eta_projection_rms": float(np.sqrt(np.mean(b_rebuilt ** 2))),
        })
        print(f"c_inj={c:.1e}  known={s_k:.3e}  rebuilt={s_r:.3e}  "
              f"rebuilt/inj={s_r/c:.3f}")

    rep = {
        "n_events": int(n),
        "truth_seed": args.truth_seed,
        "inj_seed": args.inj_seed,
        "method": ("inject a known per-muon azimuthal smearing c on a fixed J/psi "
                   "truth sample; rebuild the truth from the pseudo-data exactly as "
                   "the real analysis does; fit the per-event residual"),
        "rows": rows,
        "reading": ("the known-truth residual tracks the injected value; the "
                    "rebuilt-truth residual is the projection and is flat if the "
                    "per-event channel cannot separate detector from construction"),
        "caveat": "one truth sample and one pseudo-data draw per injected value",
    }
    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())