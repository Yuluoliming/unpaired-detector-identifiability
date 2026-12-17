"""Truth-free forward closure using the FULL-statistics anchor histograms.

WHY THIS REIMPLEMENTATION
-------------------------
Every earlier attempt to validate the simulator re-binned a capped subsample of
the pair-level shards (300k pairs split 20 ways -> ~15k per slice over ~760 mass
bins -> ~20 counts per bin). Fits on such sparse histograms returned physically
impossible widths (0.7 MeV, 304.9 MeV) and the resulting ratios were noise, not
model information. Meanwhile code/ml/check_fit_consistency.py shows the same
fitter reproduces 38/41 anchor slices at ratio 1.000 **when given the full
statistics stored histograms**.

So this script fixes the statistics rather than the model:
  * the DATA side is the stored full-statistics histogram (74.6M pairs) --
    identical to what defined the anchors, so estimator equivalence is verified,
    not assumed;
  * the SIM side resamples the observed per-pair kinematics within each slice
    (bootstrap of the truth construction) and draws one response per pair, giving
    comparable statistics;
  * both sides are fitted with the same Gaussian + quadratic background.

Truth construction (exact by design)
  from each observed pair take (pT_pair, y_pair, phi_pair) and the decay
  configuration (eta1_cm ~ 0.5*(eta1-eta2), phi1_cm ~ wrap(phi1-phi_pair)), then
  rebuild the pair at the PDG mass with lorentz_boost_dimuon. The rebuilt truth
  mass equals the PDG mass to ~1e-8 GeV, so one pass through R yields a spectrum
  whose width is the model's resolution at those kinematics. Expectation: 1.0.

Scope
  Z is reported but excluded from pass/fail: its width contains final-state
  radiation, which belongs to the truth distribution, not to R.

Run:  python code/ml/validate_hist.py [--ckpt ...] [--n-resample N] [--out DIR]

Provenance: the report records the checkpoint name, its SHA256, the resample count,
both seeds and a UTC timestamp. The result depends on --n-resample (120k default vs
150k change the Upsilon median ratio), so a quoted number must be re-run with the
same flag; the report is written to a per-checkpoint directory when --out is given
so that one experiment can no longer overwrite the delivered model's validation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

from otus_core import RESONANCES, kin_from_muons, lorentz_boost_dimuon  # noqa: E402
from otus_core import rebuild_at_mass_4vec  # corrected inverse boost
from ml.fastsim import FastSimulator  # noqa: E402
from ml import fsr as fsr_mod  # noqa: E402
from ml.validate_perbin import ETA_EDGES, PT_EDGES, fit_peak, TOLERANCE  # noqa: E402
from ml.hist_estimator import global_cb_tail, hist_width_ratio  # noqa: E402

OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml"
DSET = Path(r"D:\otus_program_data\dimuon_anchor\datasets") / "dimuon_pairs_v1"
HISTS = Path(r"D:\otus_program_data\dimuon_anchor\hists") / "anchor_mass_hists.npz"
PRIMARY = ("jpsi", "psi2s", "ups1s")
ANCHOR_FIT = {"jpsi": (2.60, 3.55), "psi2s": (3.50, 4.05),
              "ups1s": (9.10, 9.86), "ups2s": (9.92, 10.18), "z": (76.0, 106.0)}
MIN_DATA = 20_000
N_RESAMPLE = 120_000
KIN_LOAD_CAP = 400_000
SIM_SEED = 31415
RNG_SEED = 2024


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def pair_obs(pt1, eta1, phi1, pt2, eta2, phi2, mass=0.1056583755):
    px1 = pt1 * np.cos(phi1); py1 = pt1 * np.sin(phi1); pz1 = pt1 * np.sinh(eta1)
    e1 = np.sqrt(px1 ** 2 + py1 ** 2 + pz1 ** 2 + mass ** 2)
    px2 = pt2 * np.cos(phi2); py2 = pt2 * np.sin(phi2); pz2 = pt2 * np.sinh(eta2)
    e2 = np.sqrt(px2 ** 2 + py2 ** 2 + pz2 ** 2 + mass ** 2)
    PX, PY, PZ, E = px1 + px2, py1 + py2, pz1 + pz2, e1 + e2
    r = np.clip(PZ / np.maximum(E, 1e-12), -0.999999999, 0.999999999)
    return {"pt": np.hypot(PX, PY), "y": 0.5 * np.log((1 + r) / (1 - r)),
            "phi": np.arctan2(PY, PX),
            "m": np.sqrt(np.clip(E * E - PX * PX - PY * PY - PZ * PZ, 0, None))}


def load_kinematics(m_lo, m_hi, cap=KIN_LOAD_CAP, split="all"):
    keys = ("pt1", "eta1", "phi1", "q1", "pt2", "eta2", "phi2", "q2")
    acc = {k: [] for k in keys}
    tot = 0
    for sh in sorted(DSET.glob("part-*.npz")):
        with np.load(sh) as z:
            m = z["m"]
            sel = (m >= m_lo) & (m <= m_hi)
            if split != "all":
                # event-level split, identical predicate to measure_anchor --split
                eid = z["event_id"]
                sel = sel & (((eid % 2) == 0) == (split == "train"))
            if not sel.any():
                continue
            for k in keys:
                acc[k].append(z[k][sel].astype(np.float64))
            tot += int(sel.sum())
        if tot >= cap:
            break
    return {k: np.concatenate(v) for k, v in acc.items()}


def simulate_slice(sim, kin, idx, m0, n_out, rng, common_rho=0.0,
                   fsr_kernel=None, region=None):
    """Resample observed pairs in a slice and push each through R once.

    common_rho injects an event-level common pT scale with variance
    common_rho: both muons of a pair are multiplied by
    1 + sqrt(common_rho) * g with one standard normal g per pair.  This is an
    additive detector-like common mode on top of the per-muon response.
    """
    take = rng.integers(0, idx.size, size=n_out)
    src = idx[take]
    obs = pair_obs(kin["pt1"][src], kin["eta1"][src], kin["phi1"][src],
                   kin["pt2"][src], kin["eta2"][src], kin["phi2"][src])
    # CORRECTED inverse: rest-frame angles from the observed event, not the lab
    # pseudorapidity difference.
    mu1, mu2 = rebuild_at_mass_4vec(
        kin["pt1"][src], kin["eta1"][src], kin["phi1"][src],
        kin["pt2"][src], kin["eta2"][src], kin["phi2"][src], m0)
    if fsr_kernel is not None:
        mu1, mu2 = fsr_mod.dress_truth(mu1, mu2, fsr_kernel, region, rng)
    k1, k2 = kin_from_muons(mu1), kin_from_muons(mu2)
    pt1, pt2 = k1["pt"], k2["pt"]
    if common_rho > 0.0:
        g = rng.standard_normal(n_out)
        scale = 1.0 + np.sqrt(common_rho) * g
        pt1, pt2 = pt1 * scale, pt2 * scale
    return sim.dimuon(pt1, k1["eta"], k1["phi"], kin["q1"][src],
                      pt2, k2["eta"], k2["phi"], kin["q2"][src])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(OUT / "neural_response_cap3.pt"))
    ap.add_argument("--n-resample", type=int, default=N_RESAMPLE)
    ap.add_argument("--split", choices=("all", "train", "test"), default="all",
                    help="event-level split for the simulated/truth kinematics")
    ap.add_argument("--anchor-split", choices=("all", "train", "test"), default="all",
                    help="which anchor histograms/summary define the data side; use the "
                         "held-out half with --split test for a true split closure")
    ap.add_argument("--kin-cap", type=int, default=KIN_LOAD_CAP,
                    help="total pairs loaded for the truth bootstrap; the default "
                         "400k is shared across slices, so a J/psi slice received only "
                         "~2.3k of its 22k pairs, making the truth noisier than the anchor")
    ap.add_argument("--out", default=None,
                    help="output directory (default results/ml); use a per-checkpoint "
                         "directory to keep every run instead of overwriting one file")
    ap.add_argument("--common-rho", type=float, default=0.0,
                    help="event-level common pT-scale variance injected on top of "
                         "the per-muon response (0.0041 = 0.64 pct amplitude)")
    ap.add_argument("--fsr-kernel", default=None,
                    help="optional FSR kernel JSON from code/ml/build_fsr_kernel.py; "
                         "default off reproduces the delivered closure")
    ap.add_argument("--reco-binning", action="store_true",
                    help="bin simulated events by their RECONSTRUCTED kinematics, as "
                         "the data are. Off by default so existing artifacts are not "
                         "silently replaced.")
    ap.add_argument("--hist-bkg", choices=("flat", "fitted"), default="flat",
                    help="background treatment for the histogram width ratio")
    ap.add_argument("--hist-shape", choices=("gauss", "cb"), default="gauss",
                    help="peak line shape for the histogram width ratio")
    args = ap.parse_args()
    outdir = Path(args.out) if args.out else OUT
    outdir.mkdir(parents=True, exist_ok=True)
    sim = FastSimulator(args.ckpt, device="cpu", seed=SIM_SEED)
    fsr_kernel = fsr_mod.load_kernel(args.fsr_kernel) if args.fsr_kernel else None
    hist_path = (HISTS if args.anchor_split == "all"
                 else HISTS.with_name(f"anchor_mass_hists_{args.anchor_split}.npz"))
    hz = np.load(hist_path)
    cb_tails = {}
    if args.hist_shape == "cb":
        for _r in ("jpsi", "psi2s", "ups1s", "ups2s", "z"):
            if f"h_{_r}" not in hz:
                continue
            _g = global_cb_tail(hz[f"h_{_r}"], hz[f"m_edges_{_r}"], _r)
            if _g is not None:
                cb_tails[_r] = _g
    rng = np.random.default_rng(RNG_SEED)
    print(f"loaded {Path(args.ckpt).name}")
    print(f"truth-free forward closure, expectation ratio = 1.000, "
          f"tolerance {TOLERANCE*100:.0f}%\n")

    import json as _json
    summary_name = ("summary.json" if args.anchor_split == "all"
                    else f"summary_{args.anchor_split}.json")
    _summ = _json.loads((Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "anchoring" / summary_name)
                        .read_text(encoding="utf-8"))
    anchor_sigma = {}
    for _r, _sp in _summ["regions"].items():
        for _s in _sp["slices"]:
            if not _s.get("usable"):
                continue
            _ie = int(np.clip(np.searchsorted(ETA_EDGES,
                       0.5 * (_s["abseta"][0] + _s["abseta"][1]), side="right") - 1, 0, 3))
            _ip = int(np.clip(np.searchsorted(PT_EDGES,
                       0.5 * (_s["apt"][0] + _s["apt"][1]), side="right") - 1, 0, 4))
            anchor_sigma[(_r, _ie, _ip)] = _s["fit"]["sigma"]
    ckpt_path = Path(args.ckpt)
    report = {"checkpoint": ckpt_path.name,
              "ckpt_sha256": hashlib.sha256(ckpt_path.read_bytes()).hexdigest(),
              "n_resample": args.n_resample,
              "simulator_seed": SIM_SEED,
              "rng_seed": RNG_SEED,
              "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "expectation_ratio": 1.0,
              "tolerance": TOLERANCE, "primary_criteria": list(PRIMARY),
              "reco_binning": bool(args.reco_binning),
              "common_rho": args.common_rho,
              "fsr_kernel": str(args.fsr_kernel) if args.fsr_kernel else None,
              "anchor_split": args.anchor_split, "sim_split": args.split,
              "data_gate": "|sigma_data/anchor-1| <= 0.10 (verified achievable: 38/41)",
              "regions": {}}
    if args.hist_bkg != "flat" or args.hist_shape != "gauss":
        report["estimator"] = {"bkg": args.hist_bkg, "shape": args.hist_shape,
                               "cb_tails": {k: {"alpha": v["alpha"], "n": v["n"],
                                                "converged": v["converged"]}
                                            for k, v in cb_tails.items()}}

    for region in ("jpsi", "psi2s", "ups1s", "z"):
        if f"h_{region}" not in hz:
            continue
        h = hz[f"h_{region}"]
        edges = hz[f"m_edges_{region}"]
        centers = 0.5 * (edges[:-1] + edges[1:])
        m0 = RESONANCES[region].mass
        fit_w = ANCHOR_FIT[region]
        kin = load_kinematics(float(edges[0]), float(edges[-1]), args.kin_cap, args.split)
        abseta = 0.5 * (np.abs(kin["eta1"]) + np.abs(kin["eta2"]))
        apt = 0.5 * (kin["pt1"] + kin["pt2"])

        rows = []
        for ie in range(len(ETA_EDGES) - 1):
            for ip in range(len(PT_EDGES) - 1):
                hd = h[:, ie, ip].astype(np.float64)
                n_data = int(hd.sum())
                if n_data < MIN_DATA:
                    continue
                idx = np.flatnonzero((abseta >= ETA_EDGES[ie])
                                     & (abseta < ETA_EDGES[ie + 1])
                                     & (apt >= PT_EDGES[ip])
                                     & (apt < PT_EDGES[ip + 1]))
                if idx.size < 200:
                    continue
                fd = fit_peak(hd, centers, *fit_w, m0)
                if fd is None:
                    continue
                # DATA GATE: the data-side width must reproduce the anchor,
                # otherwise the slice's fit is untrustworthy and its ratio says
                # nothing about the model. code/ml/check_fit_consistency.py
                # shows 38/41 slices pass this gate at 5%.
                a_sig = anchor_sigma.get((region, ie, ip))
                if a_sig is None or abs(fd["sigma"] / a_sig - 1.0) > 0.10:
                    report.setdefault("gated_out", []).append(
                        {"region": region, "ieta": ie, "ipt": ip,
                         "sigma_data_MeV": fd["sigma"] * 1000,
                         "anchor_MeV": (a_sig or float("nan")) * 1000})
                    continue
                r = simulate_slice(sim, kin, idx, m0, args.n_resample, rng,
                                   args.common_rho, fsr_kernel, region)
                if args.reco_binning:
                    # keep only simulated events whose RECONSTRUCTED kinematics lie in
                    # this cell, which is how the data select
                    ab_r = 0.5 * (np.abs(r["eta1"]) + np.abs(r["eta2"]))
                    ap_r = 0.5 * (r["pt1"] + r["pt2"])
                    keep = ((ab_r >= ETA_EDGES[ie]) & (ab_r < ETA_EDGES[ie + 1])
                            & (ap_r >= PT_EDGES[ip]) & (ap_r < PT_EDGES[ip + 1]))
                    n_keep = int(keep.sum())
                    if n_keep < 500:
                        report.setdefault("gated_out", []).append(
                            {"region": region, "ieta": ie, "ipt": ip,
                             "sigma_data_MeV": fd["sigma"] * 1000,
                             "anchor_MeV": (a_sig or float("nan")) * 1000,
                             "reason": f"only {n_keep} simulated events stay in the cell"})
                        continue
                    r = dict(r)
                    r["m"] = r["m"][keep]
                res = hist_width_ratio(r["m"], hd, edges, region,
                                       bkg=args.hist_bkg, shape=args.hist_shape,
                                       fit_window=fit_w, cb_tail=cb_tails.get(region))
                if res is None:
                    continue
                fs = res["sim_fit"]
                fd_use = res["data_fit"]
                ratio = res["ratio"]
                rows.append({"ieta": ie, "ipt": ip,
                             "abseta": [float(ETA_EDGES[ie]), float(ETA_EDGES[ie + 1])],
                             "apt": [float(PT_EDGES[ip]), float(PT_EDGES[ip + 1])],
                             "n_data": n_data, "n_kin": int(idx.size),
                             "sigma_data_MeV": fd_use["sigma"] * 1000,
                             "sigma_sim_MeV": fs["sigma"] * 1000,
                             "ratio": float(ratio),
                             "dev": float(abs(ratio - 1.0))})

        if not rows:
            print(f"{region:6s}  no usable slices")
            report["regions"][region] = {"n_bins": 0, "rows": []}
            continue
        n_pass = int(sum(1 for x in rows if x["dev"] <= TOLERANCE))
        med = float(np.median([x["ratio"] for x in rows]))
        report["regions"][region] = {
            "n_bins": len(rows), "n_pass": n_pass, "median_ratio": med,
            "rows": rows,
            "criterion": "PASS/FAIL" if region in PRIMARY else "reference (FSR)"}
        tag = "" if region in PRIMARY else "  [reference only: FSR]"
        print(f"=== {region}  bins={len(rows)} pass={n_pass} "
              f"median_ratio={med:.3f}{tag}")
        print(f"    {'|eta|':11s} {'pT':13s} {'n_data':>9s} {'sig_data':>9s} "
              f"{'sig_sim':>9s} {'ratio':>7s}")
        for x in rows:
            flag = "ok" if x["dev"] <= TOLERANCE else "NO"
            print(f"    {x['abseta'][0]:.1f}-{x['abseta'][1]:.1f}  "
                  f"{x['apt'][0]:5.1f}-{x['apt'][1]:6.1f} {x['n_data']:>9,} "
                  f"{x['sigma_data_MeV']:>9.1f} {x['sigma_sim_MeV']:>9.1f} "
                  f"{x['ratio']:>7.3f}  {flag}")

    tot = sum(report["regions"].get(r, {}).get("n_bins", 0) for r in PRIMARY)
    ok = sum(report["regions"].get(r, {}).get("n_pass", 0) for r in PRIMARY)
    report["overall_primary"] = {"n_bins": tot, "n_pass": ok,
                                 "pass_fraction": ok / tot if tot else float("nan")}
    print("\n" + "=" * 84)
    print(f"OVERALL (primary): {ok}/{tot} slices within {TOLERANCE*100:.0f}% of 1.0")
    (outdir / "hist_validation.json").write_text(json.dumps(report, indent=1),
                                                 encoding="utf-8")
    print(f"wrote {outdir/'hist_validation.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
