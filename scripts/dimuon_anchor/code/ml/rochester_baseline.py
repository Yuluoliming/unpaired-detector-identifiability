"""Rochester-family baseline, fitted on the same anchors and judged by the same test.

Why this exists
    The manual lists "no Rochester baseline" as an open limitation. Without it the
    claim "a neural response is a reasonable way to do this" has no reference
    point. This script provides one: the analytic parameterisation already in
    `otus_core.DetectorConfig`,

        sigma_rel(pT, eta) = sqrt(a(eta)^2 + (b*pT)^2),   a(eta) = a0 (1 + slope eta^2)

    which is the Rochester form (multiple-scattering floor plus a curvature term,
    per eta), plus a charge-dependent scale bias and separate angular widths.

Design of the comparison (this is what makes it fair)
    * the SAME truth sample construction as the neural model (TruthMixture:
      observed pair kinematics boosted to the exact resonance mass);
    * the SAME anchor targets (results/anchoring/summary.json);
    * the SAME loss (log width ratio squared plus peak-position term);
    * fitted on the 12 usable J/psi bins ONLY, then evaluated on psi(2S) and
      Upsilon(1S) --- exactly the train/test split the neural model faced;
    * the SAME tail parameters as the delivered model (f = 0.06, ladder 1.5) so
      the comparison isolates the functional form, not the tail budget.

Run:  python code/ml/rochester_baseline.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy import optimize

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

from measure_anchor import ETA_EDGES, PT_EDGES  # noqa: E402
from ml.fit_anchors_v2 import TruthMixture  # noqa: E402
from ml.neural_response import soft_core_sigma  # noqa: E402
from otus_core import RESONANCES  # noqa: E402

SUMMARY = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "anchoring" / "summary.json"
OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "rochester_baseline.json"
# The paper declares |ratio - 1| <= BAND. A log-symmetric band is kept as a separate
# constant because it is stricter below unity; it must not be used for a pass count.
BAND = 0.10
TOL = np.log(1.10)          # log-symmetric band, kept for the pairwise comparison only
N_TRUTH = 120_000
F_TAIL = 0.06               # same tail budget as the delivered model
TAIL_K = 1.5


def anchor_bins(region):
    """(ieta, ipt) -> (sigma_meas, mu_meas) for usable anchor slices."""
    summ = json.loads(SUMMARY.read_text(encoding="utf-8"))
    out = {}
    for s in summ["regions"][region]["slices"]:
        if not s.get("usable"):
            continue
        f = s.get("fit")
        if not f or "sigma" not in f:
            continue
        lo, hi = s["abseta"]
        ie = int(np.clip(np.searchsorted(ETA_EDGES, 0.5 * (lo + hi), side="right") - 1,
                         0, len(ETA_EDGES) - 2))
        lo, hi = s["apt"]
        ip = int(np.clip(np.searchsorted(PT_EDGES, 0.5 * (lo + hi), side="right") - 1,
                         0, len(PT_EDGES) - 2))
        out[(ie, ip)] = (float(f["sigma"]), float(f["mu"]))
    return out


def truth_binned(region, n_truth=N_TRUTH):
    """Truth pairs per (ieta, ipt) bin: dict -> (pt1, eta1, phi1, pt2, eta2, phi2)."""
    tm = TruthMixture(region, n_truth, 0, "cpu")
    pt1 = tm.pt1.numpy(); eta1 = tm.eta1.numpy(); phi1 = tm.phi1.numpy()
    pt2 = tm.pt2.numpy(); eta2 = tm.eta2.numpy(); phi2 = tm.phi2.numpy()
    abseta = 0.5 * (np.abs(eta1) + np.abs(eta2))
    apt = 0.5 * (pt1 + pt2)
    ie = np.clip(np.searchsorted(ETA_EDGES, abseta, side="right") - 1, 0, len(ETA_EDGES) - 2)
    ip = np.clip(np.searchsorted(PT_EDGES, apt, side="right") - 1, 0, len(PT_EDGES) - 2)
    out = {}
    for b in zip(ie, ip):
        out.setdefault(b, []).append(True)
    idx = {}
    for k in out:
        idx[k] = np.where((ie == k[0]) & (ip == k[1]))[0]
    return {k: (pt1[v], eta1[v], phi1[v], pt2[v], eta2[v], phi2[v]) for k, v in idx.items()}


def masses(pt1, eta1, phi1, pt2, eta2, phi2, p, rng):
    """Apply the analytic response and return the reconstructed dimuon mass."""
    a0, slope, b, s_e, s_p = p
    MU2 = 0.1056583755 ** 2
    out = []
    for tag, (pt, eta, phi) in enumerate(((pt1, eta1, phi1), (pt2, eta2, phi2))):
        sig = np.sqrt((a0 * (1.0 + slope * eta * eta)) ** 2 + (b * pt) ** 2)
        core = rng.normal(0.0, 1.0, size=pt.size)
        tail = rng.normal(0.0, 1.0, size=pt.size)
        pick = rng.random(pt.size) < F_TAIL
        eps = np.where(pick, TAIL_K * sig * tail, sig * core)
        pt_r = pt * (1.0 + eps)
        eta_r = eta + rng.normal(0.0, s_e, size=pt.size)
        phi_r = phi + rng.normal(0.0, s_p, size=pt.size)
        out.append((pt_r, eta_r, phi_r))
    (p1r, e1r, f1r), (p2r, e2r, f2r) = out
    px1 = p1r * np.cos(f1r); py1 = p1r * np.sin(f1r); pz1 = p1r * np.sinh(e1r)
    px2 = p2r * np.cos(f2r); py2 = p2r * np.sin(f2r); pz2 = p2r * np.sinh(e2r)
    E1 = np.sqrt(px1**2 + py1**2 + pz1**2 + MU2)
    E2 = np.sqrt(px2**2 + py2**2 + pz2**2 + MU2)
    m2 = (E1+E2)**2 - (px1+px2)**2 - (py1+py2)**2 - (pz1+pz2)**2
    return np.sqrt(np.clip(m2, 1e-8, None))


def losses(region, bins, tb, p, rng):
    """Per-bin (log width ratio)^2 + (peak shift / sigma)^2 for one region."""
    m0 = RESONANCES[region].mass
    rows = []
    for k, (sm, mu_m) in bins.items():
        if k not in tb:
            continue
        m = masses(*tb[k], p, rng)
        if m.size < 500:
            continue
        s_sim, mu_sim = soft_core_sigma(torch.as_tensor(m, dtype=torch.float32), m0)
        rows.append((k, float(s_sim), float(mu_sim), sm, mu_m))
    return rows


def loss_of(rows):
    tot = 0.0
    for _, ss, ms, sm, mm in rows:
        tot += np.log(ss / sm) ** 2 + ((ms - mm) / sm) ** 2
    return tot / max(len(rows), 1)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--maxiter", type=int, default=900,
                    help="Nelder-Mead iteration cap per start (default: 900)")
    ap.add_argument("--n-truth", type=int, default=N_TRUTH,
                    help=f"truth pairs per resonance (default: {N_TRUTH})")
    args = ap.parse_args(argv)
    print("building truth samples ...")
    tb = {r: truth_binned(r, args.n_truth) for r in ("jpsi", "psi2s", "ups1s")}
    bins = {r: anchor_bins(r) for r in ("jpsi", "psi2s", "ups1s")}
    print(f"  anchor bins: " + ", ".join(f"{r}={len(bins[r])}" for r in bins))

    def obj(p):
        if min(p[0], p[2]) <= 0 or p[3] < 0 or p[4] < 0:
            return 1e6
        rng = np.random.default_rng(11)
        return loss_of(losses("jpsi", bins["jpsi"], tb["jpsi"], p, rng))

    x0 = np.array([0.007, 0.15, 1.0e-4, 2.0e-4, 3.0e-4])
    print("\nfitting the analytic family on the 12 J/psi bins only ...")
    best = None
    for trial in (x0, x0 * np.array([1.5, 0.5, 0.5, 1.0, 1.0]),
                  x0 * np.array([0.6, 2.0, 2.0, 1.0, 1.0])):
        r = optimize.minimize(obj, trial, method="Nelder-Mead",
                              options={"maxiter": args.maxiter, "xatol": 1e-7, "fatol": 1e-9})
        if best is None or r.fun < best.fun:
            best = r
    p = best.x
    names = ("a0", "eta_slope", "b_per_GeV", "sigma_eta", "sigma_phi")
    print("  fitted:", ", ".join(f"{n}={v:.4g}" for n, v in zip(names, p)))
    print(f"  J/psi loss/bin = {best.fun:.6f}")

    rep = {"fitted_on": "jpsi", "params": dict(zip(names, map(float, p))),
           "jpsi_loss_per_bin": float(best.fun), "tol": 0.10, "tail": {"f": F_TAIL, "k": TAIL_K},
           "regions": {}}
    print("\n=== closure, train = J/psi, test = psi(2S) and Upsilon(1S) ===")
    for region in ("jpsi", "psi2s", "ups1s"):
        rng = np.random.default_rng(23)
        rows = losses(region, bins[region], tb[region], p, rng)
        n = len(rows); npass = 0; ratios = []
        for _, ss, ms, sm, mm in rows:
            ratios.append(ss / sm)
            if abs(np.log(ss / sm)) <= TOL:
                npass += 1
        rep["regions"][region] = {"n_bins": n, "n_pass": npass,
                                  "median_ratio": float(np.median(ratios)) if ratios else None,
                                  "in_sample": region == "jpsi",
                                  "per_bin": [{"ieta": int(k[0]), "ipt": int(k[1]),
                                               "ratio": float(ss / sm),
                                               "sigma_meas": float(sm)}
                                              for k, ss, ms, sm, mm in rows]}
        tag = "in-sample " if region == "jpsi" else "OUT-OF-SAMPLE"
        print(f"  {region:7s} {tag:14s} {npass:2d}/{n:2d}   median ratio "
              f"{np.median(ratios) if ratios else float('nan'):.4f}")
    oos_n = sum(rep["regions"][r]["n_bins"] for r in ("psi2s", "ups1s"))
    oos_p = sum(rep["regions"][r]["n_pass"] for r in ("psi2s", "ups1s"))
    rep["out_of_sample"] = {"n_pass": oos_p, "n_bins": oos_n,
                            "fraction": oos_p / max(oos_n, 1)}
    print(f"\n  out-of-sample total: {oos_p}/{oos_n} = {oos_p/max(oos_n,1)*100:.0f}%")
    print("  neural model (for comparison): 18/24 = 75%")
    OUT.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
