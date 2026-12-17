"""P1' — forward closure with an expectation of exactly 1.0.

WHY THIS REPLACES THE SQRT-2 TESTS
----------------------------------
Every earlier validation rebuilt the truth proxy from RECONSTRUCTED muons, which
left the individual muons smeared and made the simulator's output double-smeared.
That forced an expectation of sqrt(2), which silently assumes the two smearings
are independent and that variances add -- false for a non-Gaussian response.
Chasing that criterion produced 4/43 -> 8/42 -> 2/39 across three model
rewrites without convergence.

This test constructs the truth directly instead:

  for each real pair, take the pair-level observables (pT_pair, y_pair, phi_pair)
  and the decay configuration (eta1_cm, phi1_cm) read off the observed muons,
  then rebuild an EXACT mass-eigenstate pair with lorentz_boost_dimuon at the PDG
  mass. Its invariant mass is the PDG mass by construction, so a single pass
  through R produces a mass spectrum whose width is the model's resolution at
  those kinematics. The data's width is the detector's resolution at the same
  kinematics. Expectation ratio = 1.0, with no variance-addition assumption.

Approximations, stated
  * eta1_cm ~ 0.5 * (eta1 - eta2) uses the standard massless relation
    eta_i ~ y +- eta_cm. The residual error is O(m^2/pT^2) and is small here.
  * phi1_cm ~ wrap(phi1 - phi_pair) measures the azimuth in the pair frame.
  * the pair (pT, y, phi) are taken from the observed pair, so the sample's
    kinematic weights match the data; the mass width is boost invariant so this
    does not bias the width comparison, only the binning.

Z is reported but NOT used as a pass/fail criterion: its width contains
final-state radiation, which belongs to the truth distribution, not to R.

Run:  python code/ml/validate_forward.py [--ckpt ...]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

from otus_core import RESONANCES, kin_from_muons, lorentz_boost_dimuon  # noqa: E402
from ml.fastsim import FastSimulator  # noqa: E402
from ml.shape_objective import load_shape_targets  # noqa: E402
# NOTE: validate_simulator.load_real truncates each region to a NARROW mass
# window (Upsilon: 9.25-9.68) which is narrower than the anchor fit range
# (9.10-9.86). Fitting a truncated peak returned 160.9 MeV where the anchor says
# 60.25 MeV. Loading over the anchor's full range is mandatory for estimator
# equivalence.
from ml.validate_perbin import (ETA_EDGES, PT_EDGES, fit_peak,  # noqa: E402
                                MIN_PER_BIN, TOLERANCE)

OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml"
M_MU = 0.1056583755
PRIMARY = ("jpsi", "psi2s", "ups1s")

# The calibration window and binning are copied verbatim from
# code/measure_anchor.py. An "adaptive" per-slice window was tried and was
# WRONG: it was narrower than the calibration window and biased sigma by more
# than 2x on a curved continuum (Upsilon 0-0.6, pT 5-8: 141.7 MeV instead of the
# anchor's 60.25 MeV). code/ml/check_fit_consistency.py demonstrates that this
# exact window reproduces 38/41 anchor slices at ratio 1.000, so estimator
# equivalence is a verified property here, not an assumption.
ANCHOR_FIT_WINDOW = {
    "jpsi": (2.60, 3.55), "psi2s": (3.50, 4.05),
    "ups1s": (9.10, 9.86), "ups2s": (9.92, 10.18), "z": (76.0, 106.0),
}


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def pair_observables(pt, eta, phi, mass=M_MU):
    px = pt * np.cos(phi); py = pt * np.sin(phi)
    pz = pt * np.sinh(eta)
    e = np.sqrt(px * px + py * py + pz * pz + mass * mass)
    PX, PY, PZ, E = px[0] + px[1], py[0] + py[1], pz[0] + pz[1], e[0] + e[1]
    m = np.sqrt(np.clip(E * E - PX * PX - PY * PY - PZ * PZ, 0, None))
    pt_p = np.hypot(PX, PY)
    r = np.clip(PZ / np.maximum(E, 1e-12), -0.999999999, 0.999999999)
    y = 0.5 * np.log((1 + r) / (1 - r))
    return {"m": m, "pt": pt_p, "y": y, "phi": np.arctan2(PY, PX)}


def build_truth_from_observed(d, m0):
    """Exact-mass truth pair with the observed bulk kinematics and decay angles."""
    obs = pair_observables(
        (d["pt1"], d["pt2"]), (d["eta1"], d["eta2"]), (d["phi1"], d["phi2"]))
    eta1_cm = 0.5 * (d["eta1"] - d["eta2"])
    phi1_cm = wrap(d["phi1"] - obs["phi"])
    mu1, mu2 = lorentz_boost_dimuon(obs["pt"], obs["y"], obs["phi"], m0,
                                    eta1_cm, phi1_cm)
    return kin_from_muons(mu1), kin_from_muons(mu2)


DSET = Path(r"D:\otus_program_data\dimuon_anchor\datasets") / "dimuon_pairs_v1"
MAX_PAIRS = {"jpsi": 400_000, "psi2s": 300_000, "ups1s": 300_000, "z": 400_000}


def load_real_wide(region: str, m_lo: float, m_hi: float) -> dict:
    """Load real pairs over the anchor's full mass range (no inner truncation)."""
    cap = MAX_PAIRS[region]
    keys = ("pt1", "eta1", "phi1", "q1", "pt2", "eta2", "phi2", "q2")
    acc = {k: [] for k in keys}
    acc["m"] = []
    tot = 0
    for sh in sorted(DSET.glob("part-*.npz")):
        with np.load(sh) as z:
            m = z["m"]
            sel = (m >= m_lo) & (m <= m_hi)
            if not sel.any():
                continue
            for k in keys:
                acc[k].append(z[k][sel].astype(np.float64))
            acc["m"].append(m[sel])
            tot += int(sel.sum())
        if tot >= cap:
            break
    return {k: np.concatenate(v)[:cap] for k, v in acc.items()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(OUT / "neural_response_ladder3.pt"))
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    sim = FastSimulator(args.ckpt, device="cpu", seed=777)
    print(f"loaded {Path(args.ckpt).name}")
    print(f"P1' forward closure — expectation ratio = 1.000 "
          f"(pass if within {TOLERANCE*100:.0f}%)\n")

    report = {"checkpoint": Path(args.ckpt).name, "expectation_ratio": 1.0,
              "tolerance": TOLERANCE, "regions": {},
              "primary_criteria": list(PRIMARY)}
    _hz = np.load(Path(r"D:\otus_program_data\dimuon_anchor\hists") / "anchor_mass_hists.npz")
    print("binning and fit windows copied verbatim from code/measure_anchor.py")

    for region in ("jpsi", "psi2s", "ups1s", "z"):
        _edges = _hz[f"m_edges_{region}"]
        d = load_real_wide(region, float(_edges[0]), float(_edges[-1]))
        m0 = RESONANCES[region].mass
        k1, k2 = build_truth_from_observed(d, m0)
        # sanity: the rebuilt truth must have the PDG mass
        chk = pair_observables((k1["pt"], k2["pt"]), (k1["eta"], k2["eta"]),
                               (k1["phi"], k2["phi"]))
        max_dev = float(np.max(np.abs(chk["m"] - m0)))
        r = sim.dimuon(k1["pt"], k1["eta"], k1["phi"], d["q1"],
                       k2["pt"], k2["eta"], k2["phi"], d["q2"])

        abseta_d = 0.5 * (np.abs(d["eta1"]) + np.abs(d["eta2"]))
        apt_d = 0.5 * (d["pt1"] + d["pt2"])
        abseta_s = 0.5 * (np.abs(r["eta1"]) + np.abs(r["eta2"]))
        apt_s = 0.5 * (r["pt1"] + r["pt2"])

        rows = []
        for ie in range(len(ETA_EDGES) - 1):
            for ip in range(len(PT_EDGES) - 1):
                md = ((abseta_d >= ETA_EDGES[ie]) & (abseta_d < ETA_EDGES[ie + 1])
                      & (apt_d >= PT_EDGES[ip]) & (apt_d < PT_EDGES[ip + 1]))
                ms = ((abseta_s >= ETA_EDGES[ie]) & (abseta_s < ETA_EDGES[ie + 1])
                      & (apt_s >= PT_EDGES[ip]) & (apt_s < PT_EDGES[ip + 1]))
                if md.sum() < MIN_PER_BIN or ms.sum() < MIN_PER_BIN:
                    continue
                fit_w = ANCHOR_FIT_WINDOW[region]
                sedges = _hz[f"m_edges_{region}"]
                scenter = 0.5 * (sedges[:-1] + sedges[1:])
                hd = np.histogram(d["m"][md], bins=sedges)[0].astype(np.float64)
                hs = np.histogram(r["m"][ms], bins=sedges)[0].astype(np.float64)
                nb = hd.size
                kk = max(3, int(0.15 * nb))
                bkg = float(np.median(np.r_[hd[:kk], hd[-kk:]]))
                fd = fit_peak(hd, scenter, *fit_w, m0)
                if fd is None:
                    continue
                signal = fd["A"] * fd["sigma"] * np.sqrt(2 * np.pi) / fd["binw"]
                hs = hs * (signal / max(hs.sum(), 1.0)) + bkg
                fs = fit_peak(hs, scenter, *fit_w, m0)
                if fs is None:
                    continue
                ratio = fs["sigma"] / fd["sigma"]
                rows.append({"ieta": ie, "ipt": ip,
                             "abseta": [float(ETA_EDGES[ie]), float(ETA_EDGES[ie + 1])],
                             "apt": [float(PT_EDGES[ip]), float(PT_EDGES[ip + 1])],
                             "n_data": int(md.sum()),
                             "fit_window_GeV": [float(fit_w[0]), float(fit_w[1])],
                             "sigma_data_MeV": fd["sigma"] * 1000,
                             "sigma_sim_MeV": fs["sigma"] * 1000,
                             "ratio": float(ratio),
                             "dev": float(abs(ratio - 1.0))})

        if not rows:
            print(f"{region:6s}  no usable bins (truth mass dev {max_dev:.2e})")
            report["regions"][region] = {"n_bins": 0, "rows": []}
            continue
        n_pass = int(sum(1 for x in rows if x["dev"] <= TOLERANCE))
        med = float(np.median([x["ratio"] for x in rows]))
        report["regions"][region] = {
            "n_bins": len(rows), "n_pass": n_pass, "median_ratio": med,
            "truth_mass_max_dev_GeV": max_dev, "rows": rows,
            "criterion": "PASS/FAIL" if region in PRIMARY else "reference only (FSR)"}
        tag = "" if region in PRIMARY else "  [reference only: FSR belongs to truth]"
        print(f"=== {region}  bins={len(rows)} pass={n_pass} "
              f"median_ratio={med:.3f}  truthMassMaxDev={max_dev:.2e} GeV{tag}")
        print(f"    {'|eta|':11s} {'pT':13s} {'n_data':>8s} {'sig_data':>9s} "
              f"{'sig_sim':>9s} {'ratio':>7s}")
        for x in rows:
            flag = "ok" if x["dev"] <= TOLERANCE else "NO"
            print(f"    {x['abseta'][0]:.1f}-{x['abseta'][1]:.1f}  "
                  f"{x['apt'][0]:5.1f}-{x['apt'][1]:6.1f} {x['n_data']:>8,} "
                  f"{x['sigma_data_MeV']:>9.1f} {x['sigma_sim_MeV']:>9.1f} "
                  f"{x['ratio']:>7.3f}  {flag}")

    tot = sum(report["regions"][r]["n_bins"] for r in PRIMARY
              if report["regions"].get(r))
    ok = sum(report["regions"][r]["n_pass"] for r in PRIMARY
             if report["regions"].get(r))
    report["overall_primary"] = {"n_bins": tot, "n_pass": ok,
                                 "pass_fraction": ok / tot if tot else float("nan")}
    print("\n" + "=" * 84)
    print(f"OVERALL (primary regions only): {ok}/{tot} bins within "
          f"{TOLERANCE*100:.0f}% of 1.0")
    (OUT / "forward_validation.json").write_text(json.dumps(report, indent=1),
                                                 encoding="utf-8")
    print(f"wrote {OUT/'forward_validation.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
