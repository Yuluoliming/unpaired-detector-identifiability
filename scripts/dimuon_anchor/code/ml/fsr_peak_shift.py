"""Peak-position shift from FSR dressing (H7).

For each resonance, resample observed pairs at the anchor mass, push them
through the delivered response with and without FSR dressing, histogram the
reconstructed dimuon mass in the same bins as the anchor fit, and fit the
Gaussian + quadratic model of measure_anchor.  The report compares

    mu(FSR) - mu(noFSR)       simulated shift caused by the kernel
    mu(anchor) - m_PDG        the measured anchor offset (Table V)

so the two effects are not conflated.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code") / "ml"))

import measure_anchor as ma  # noqa: E402
from ml import fsr as fsr_mod  # noqa: E402
from ml import validate_hist as vh  # noqa: E402


def one(region, sim, kin, idx, edges, kernel, n, seed):
    rng = np.random.default_rng(seed)
    m = vh.simulate_slice(sim, kin, idx, ma.RESONANCES[region].mass, n, rng,
                          fsr_kernel=kernel, region=region)["m"]
    counts, _ = np.histogram(m, bins=edges)
    centers = 0.5 * (edges[:-1] + edges[1:])
    fit = ma.fit_slice(counts, centers, ma.REGIONS[region],
                       kind="gauss", tag="fsr", pdg=ma.RESONANCES[region].mass)
    return {"n": int(n), "mu": float(fit["fit"]["mu"]),
            "mu_err": float(fit["fit"]["mu_err"]),
            "sigma": float(fit["fit"]["sigma"]),
            "sigma_err": float(fit["fit"]["sigma_err"]),
            "n_fit_events": int(counts.sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "neural_response_v26_meanlim.pt"))
    ap.add_argument("--hists", default=str(Path(r"D:\otus_program_data\dimuon_anchor\hists") / "anchor_mass_hists.npz"))
    ap.add_argument("--kernel", required=True)
    ap.add_argument("--out", default=str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "fsr_peak_shift.json"))
    ap.add_argument("--n", type=int, default=500000)
    ap.add_argument("--seed", type=int, default=20261107)
    ap.add_argument("--regions", default="jpsi,ups1s")
    args = ap.parse_args()

    kernel = fsr_mod.load_kernel(args.kernel)
    sim = vh.FastSimulator(args.ckpt, device="cpu", seed=vh.SIM_SEED)
    hz = np.load(args.hists)
    summary = json.loads((Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "anchoring" / "summary.json").read_text())
    out = {"kernel": args.kernel, "n": args.n, "seed": args.seed,
           "note": ("mu(FSR)-mu(noFSR) is the simulated shift from the kernel; "
                    "mu(anchor)-m_PDG is the measured offset, from "
                    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/anchoring/summary.json"),
           "regions": {}}
    for region in args.regions.split(","):
        region = region.strip()
        if not region:
            continue
        edges = hz["m_edges_" + region]
        kin = vh.load_kinematics(float(edges[0]), float(edges[-1]),
                                 vh.KIN_LOAD_CAP, "all")
        idx = np.arange(kin["pt1"].size)
        base = one(region, sim, kin, idx, edges, None, args.n, args.seed)
        fsr = one(region, sim, kin, idx, edges, kernel, args.n, args.seed)
        anchor = summary["regions"][region]["inclusive"]["fit"]
        m_pdg = ma.RESONANCES[region].mass
        out["regions"][region] = {
            "m_pdg_GeV": float(m_pdg),
            "no_fsr": base,
            "fsr": fsr,
            "shift_mev": float(1e3 * (fsr["mu"] - base["mu"])),
            "anchor": {"mu": float(anchor["mu"]),
                       "mu_minus_pdg_mev": float(1e3 * (anchor["mu"] - m_pdg)),
                       "sigma": float(anchor["sigma"]),
                       "sigma_mev": float(1e3 * anchor["sigma"])},
        }
        print(region, "mu noFSR", round(base["mu"], 6), "FSR", round(fsr["mu"], 6),
              "shift", round(1e3 * (fsr["mu"] - base["mu"]), 2), "MeV;",
              "anchor mu-mPDG", round(1e3 * (anchor["mu"] - m_pdg), 2), "MeV")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())