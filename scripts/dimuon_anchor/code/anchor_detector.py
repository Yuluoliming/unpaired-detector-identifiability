"""Inverse-fit DetectorConfig to the measured resonance anchors.

Input  : results/anchoring/summary.json  (real CMS 2012 data, see
         docs/anchoring/00_measured_anchors.md)
Output : results/anchoring/detector_config_fit.json
         results/anchoring/detector_config_fit.txt

Method
  For a candidate DetectorConfig we generate a J/psi (and Upsilon) sample with
  broad truth kinematics, apply the response, bin on the RECONSTRUCTED
  (|eta|_pair, pT_pair) exactly as the real measurement did, and compute the
  core sigma of the reconstructed mass with the same quantile estimator.
  The objective is sum_bins [log(sigma_sim / sigma_measured)]^2 over the usable
  measured slices.

Discipline
  * Common random numbers: the truth sample and the RNG stream are fixed, so the
    objective is a deterministic smooth function of the parameters.
  * The Z anchors are NOT used in the fit; they are held out as a transfer check.
  * Documented approximations: the truth pT/y spectrum of the synthetic sample is
    broad and flat rather than the real one, and core sigma is estimated by
    central-68.3% quantiles rather than an unbinned fit. Both are recorded in the
    output so the result cannot be over-claimed.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import optimize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

from otus_core import (DetectorConfig, RESONANCES, SyntheticDetector,
                       dimuon_from_kinematics, kin_from_muons,
                       lorentz_boost_dimuon)

RES = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "anchoring"
ETA_EDGES = np.array([0.0, 0.6, 1.2, 1.8, 2.4])
PT_EDGES = np.array([3.5, 5.0, 8.0, 15.0, 40.0, 200.0])
MIN_N = 20_000
FIT_REGIONS = ("jpsi", "ups1s")


def core_halfwidth(m, frac=0.3415):
    lo, hi = np.quantile(m, [0.5 - frac / 2, 0.5 + frac / 2])
    return float(0.5 * (hi - lo))


def load_targets():
    d = json.loads((RES / "summary.json").read_text(encoding="utf-8"))
    out = []
    for k in d["regions"]:
        for s in d["regions"][k]["slices"]:
            if not s.get("usable") or s["n_window"] < MIN_N:
                continue
            f = s["fit"]
            if not np.isfinite(f["sigma"]):
                continue
            out.append({"region": k, "abseta": s["abseta"], "apt": s["apt"],
                        "sigma": f["sigma"], "n": int(s["n_window"])})
    return out


# --------------------------------------------------------------------------- #
# fixed truth sample (common random numbers across all objective evaluations)
# --------------------------------------------------------------------------- #
def make_truth(mass, n, seed):
    rng = np.random.default_rng(seed)
    pt = rng.uniform(3.0, 140.0, n)          # dimuon pT (broad, deliberately flat)
    y = rng.uniform(-2.6, 2.6, n)            # dimuon rapidity
    phi = rng.uniform(-np.pi, np.pi, n)
    e1 = rng.normal(0.0, 1.2, n)             # CM decay angle
    p1 = rng.uniform(-np.pi, np.pi, n)
    mu1, mu2 = lorentz_boost_dimuon(pt, y, phi, mass, e1, p1)
    return kin_from_muons(mu1), kin_from_muons(mu2)


CACHE: dict[str, tuple] = {}

N_SAMPLE = {"jpsi": 700_000, "ups1s": 500_000, "z": 400_000}


def get_truth(region: str):
    if region not in CACHE:
        CACHE[region] = make_truth(RESONANCES[region].mass, N_SAMPLE[region], seed=2024)
    return CACHE[region]


def simulate_bins(cfg: DetectorConfig, region: str, tpair: tuple):
    """Apply the response to a truth-level resonance pair sample and bin.

    `tpair` is the (kin1, kin2) tuple produced by make_truth.
    """
    k1, k2 = tpair
    det1 = SyntheticDetector(cfg, seed=99)
    det2 = SyntheticDetector(cfg, seed=100)
    ev = np.arange(k1["pt"].size)
    r1 = det1.respond({"pt": k1["pt"], "eta": k1["eta"], "phi": k1["phi"]}, event_ids=ev)
    r2 = det2.respond({"pt": k2["pt"], "eta": k2["eta"], "phi": k2["phi"]}, event_ids=ev)
    keep = r1["pass"] & r2["pass"]
    d = dimuon_from_kinematics(r1["pt_reco"][keep], r1["eta_reco"][keep],
                              r1["phi_reco"][keep], r2["pt_reco"][keep],
                              r2["eta_reco"][keep], r2["phi_reco"][keep])
    abseta = 0.5 * (np.abs(r1["eta_reco"][keep]) + np.abs(r2["eta_reco"][keep]))
    apt = 0.5 * (r1["pt_reco"][keep] + r2["pt_reco"][keep])
    ie = np.clip(np.searchsorted(ETA_EDGES, abseta, side="right") - 1, 0, 3)
    ip = np.clip(np.searchsorted(PT_EDGES, apt, side="right") - 1, 0, 4)
    out = {}
    for ieta in range(4):
        for ipt in range(5):
            m = (ie == ieta) & (ip == ipt)
            if m.sum() < 5000:
                continue
            out[(ieta, ipt)] = (core_halfwidth(d["m"][m]), int(m.sum()))
    return out


def eta_bin_of(lo, hi):
    c = 0.5 * (lo + hi)
    return int(np.clip(np.searchsorted(ETA_EDGES, c, side="right") - 1, 0, 3))


def pt_bin_of(lo, hi):
    c = 0.5 * (lo + hi)
    return int(np.clip(np.searchsorted(PT_EDGES, c, side="right") - 1, 0, 4))


def objective(theta, targets, verbose=False):
    a0, slope, b, tfrac, tscale = theta
    cfg = DetectorConfig(res_a0=a0, res_a_eta_slope=slope, res_b=b,
                         tail_frac=tfrac, tail_scale=tscale)
    total, used, detail = 0.0, 0, []
    for region in FIT_REGIONS:
        t = get_truth(region)
        sim = simulate_bins(cfg, region, t)
        for tg in targets:
            if tg["region"] != region:
                continue
            key = (eta_bin_of(*tg["abseta"]), pt_bin_of(*tg["apt"]))
            if key not in sim:
                continue
            s_sim, nsim = sim[key]
            r = np.log(s_sim / tg["sigma"])
            total += r * r
            used += 1
            detail.append({"region": region, "key": key,
                           "sigma_sim": s_sim, "sigma_meas": tg["sigma"],
                           "ratio": s_sim / tg["sigma"], "n_sim": nsim})
    if verbose:
        return total, used, detail
    return total


def main() -> int:
    t0 = time.time()
    targets = load_targets()
    print(f"targets loaded: {len(targets)} usable measured slices "
          f"(regions used in fit: {FIT_REGIONS})")
    print(f"  e.g. {targets[0]}")

    x0 = np.array([DetectorConfig().res_a0,
                   DetectorConfig().res_a_eta_slope,
                   DetectorConfig().res_b,
                   DetectorConfig().tail_frac,
                   DetectorConfig().tail_scale])
    f0 = objective(x0, targets)
    print(f"objective at default config = {f0:.4f}")

    bounds = [(0.003, 0.06), (0.0, 1.2), (0.0, 2e-3), (0.0, 0.25), (1.0, 9.0)]
    best = None
    starts = [x0, np.array([0.03, 0.4, 3e-4, 0.06, 3.0])]
    for start_i, start in enumerate(starts):
        res = optimize.minimize(objective, start, args=(targets,), method="Nelder-Mead",
                                options=dict(maxiter=260, xatol=1e-4, fatol=1e-6,
                                             adaptive=True))
        print(f"  start {start_i}: objective {res.fun:.5f}  "
              f"n_eval={res.nfev}  t={time.time()-t0:.0f}s", flush=True)
        if best is None or res.fun < best.fun:
            best = res

    th = np.clip(best.x, [b[0] for b in bounds], [b[1] for b in bounds])
    cfg = DetectorConfig(res_a0=float(th[0]), res_a_eta_slope=float(th[1]),
                         res_b=float(th[2]), tail_frac=float(th[3]),
                         tail_scale=float(th[4]))
    total, used, detail = objective(th, targets, verbose=True)

    # held-out transfer check on the Z (never used in the fit)
    zt = [t for t in targets if t["region"] == "z"]
    z_lines = []
    if zt:
        t = make_truth(RESONANCES["z"].mass, 800_000, seed=2031)
        sim = simulate_bins(cfg, "z", t)
        for tg in zt:
            key = (eta_bin_of(*tg["abseta"]), pt_bin_of(*tg["apt"]))
            if key in sim:
                s, _ = sim[key]
                z_lines.append({"abseta": tg["abseta"], "apt": tg["apt"],
                                "sigma_sim": s, "sigma_meas": tg["sigma"],
                                "ratio": s / tg["sigma"]})

    print("\n--- fitted DetectorConfig ---")
    for k, v in cfg.to_dict().items():
        print(f"  {k:20s} = {v}")
    print(f"\nobjective = {total:.5f} over {used} bins  "
          f"(RMS log-ratio = {np.sqrt(total/max(used,1)):.4f})")
    print("\n--- per-bin reproduction (fit regions) ---")
    print(f"  {'region':7s} {'|eta| bin':10s} {'pT bin':14s} {'sim[MeV]':>9s} "
          f"{'meas[MeV]':>10s} {'ratio':>7s}")
    Eb = ETA_EDGES
    Pb = PT_EDGES
    for d in detail:
        ieta, ipt = d["key"]
        print(f"  {d['region']:7s} {Eb[ieta]:.1f}-{Eb[ieta+1]:.1f}   "
              f"{Pb[ipt]:5.1f}-{Pb[ipt+1]:6.1f}  {d['sigma_sim']*1000:9.2f} "
              f"{d['sigma_meas']*1000:10.2f} {d['ratio']:7.3f}")
    if z_lines:
        print("\n--- HELD-OUT Z transfer check (not used in the fit) ---")
        for z in z_lines:
            print(f"  |eta| {z['abseta'][0]:.1f}-{z['abseta'][1]:.1f}  "
                  f"pT {z['apt'][0]:5.1f}-{z['apt'][1]:6.1f}  "
                  f"sim={z['sigma_sim']*1000:8.1f} MeV  meas={z['sigma_meas']*1000:8.1f} MeV"
                  f"  ratio={z['ratio']:.3f}")

    out = {
        "config": cfg.to_dict(),
        "objective": float(total), "n_bins_used": int(used),
        "rms_log_ratio": float(np.sqrt(total / max(used, 1))),
        "fit_regions": list(FIT_REGIONS),
        "targets_n": len(targets),
        "per_bin": detail,
        "z_heldout": z_lines,
        "approximations": [
            "truth pT/y spectra of the synthetic sample are broad and flat, not the real ones",
            "core sigma from central-68.3% quantiles, not an unbinned fit",
            "real-data binning uses reconstructed quantities; truth-level migration not unfolded",
            "combinatorial background in the real data is modelled by a quadratic; residual bias unknown",
        ],
        "wall_s": round(time.time() - t0, 1),
    }
    (RES / "detector_config_fit.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"\nwrote {RES/'detector_config_fit.json'}   wall={time.time()-t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
