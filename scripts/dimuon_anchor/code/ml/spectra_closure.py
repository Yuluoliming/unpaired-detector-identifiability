"""pT and |eta| spectral closure: Pythia truth prior -> simulator -> data.

WHY THE TRUTH INPUT MUST BE THE PRIOR, NOT THE OBSERVED KINEMATICS
------------------------------------------------------------------
`build_region` (used by the mass-closure tests) rebuilds the truth from the
OBSERVED pair kinematics inside the mass window. That is fine for the mass
observable, because the mass is regenerated at the PDG value and the window is
the thing under test. It is NOT fine for pT or eta: those windows are background
dominated in this trigger stream, so the reconstructed truth would inherit the
background kinematics and the comparison against data would be circular.

Here the truth sample is the Pythia z-prior, and the data side is
SIDEBAND-SUBTRACTED, so the two sides are independent.

Sideband subtraction
    signal window  |m - m0| <= 3 sigma_anchor
    sideband       |m - m0| in (3, 6] sigma_anchor, both sides
    weight         1 in the signal window, -w_b in each sideband with
                   w_b = N_signal_bins / (2 * N_sideband_bins) per bin width,
                   so the background cancels on average.

Run:  python code/ml/spectra_closure.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

from otus_core import RESONANCES  # noqa: E402
from ml.fastsim import FastSimulator, pair_observables  # noqa: E402
from ml.zprior import load as load_prior  # noqa: E402
from plots.refplots import ratio_plot_single  # noqa: E402

DSET = Path(r"D:\otus_program_data\dimuon_anchor\datasets") / "dimuon_pairs_v1"
SUMMARY = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "anchoring" / "summary.json"
OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml"
CKPT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "neural_response_v7.pt"
ETA_EDGES = [0.0, 0.6, 1.2, 1.8, 2.4]


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def load_window(m_lo, m_hi, cap=3_000_000):
    keys = ("m", "pt", "y", "pt1", "eta1", "phi1", "q1", "pt2", "eta2", "phi2", "q2",
            "event_id")
    acc = {k: [] for k in keys}
    tot = 0
    for sh in sorted(DSET.glob("part-*.npz")):
        with np.load(sh) as z:
            m = z["m"]
            sel = (m >= m_lo) & (m <= m_hi)
            if not sel.any():
                continue
            for k in keys:
                acc[k].append(z[k][sel].astype(np.float64))
            tot += int(sel.sum())
        if tot >= cap:
            break
    return {k: np.concatenate(v) for k, v in acc.items()}


def sideband_weights(m, m0, sig, n_sig=3.0, n_sb=6.0):
    d = np.abs(m - m0)
    sig_w = sig * n_sig
    sb_hi = sig * n_sb
    w = np.zeros_like(m)
    w[d <= sig_w] = 1.0
    w[(d > sig_w) & (d <= sb_hi)] = -1.0
    # normalise so the sideband total cancels: each sideband event carries
    # -(signal width / total sideband width) so the areas match
    return w * (sig_w / max(sb_hi - sig_w, 1e-9))


def muon_arrays(p):
    return {"pt": np.concatenate([p["pt1"], p["pt2"]]),
            "abseta": np.concatenate([np.abs(p["eta1"]), np.abs(p["eta2"])])}


def tile_w(w):
    """Per-muon weights: each pair weight applies to both muons (the bug that
    raised 'weights should have the same shape as a' was a 2N-vs-N mismatch)."""
    return np.concatenate([w, w])


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    anc = json.loads(SUMMARY.read_text(encoding="utf-8"))
    sim = FastSimulator(str(CKPT), device="cpu", seed=2024)
    report = {}
    # The ranges must cover the data. These were 0-20 (pair) and 0-15 (muon),
    # which truncated the distributions: the reported "median data 14.2" for the
    # pair pT was an artefact of the upper edge, not a measured median (the true
    # value is ~26 GeV). The `_z` duplicates computed the same quantity with the
    # correct 0-60 range and were the only trustworthy entries; the primaries now
    # use that range and the duplicates are gone.
    bins = {"pt_pair": np.linspace(0, 60, 41), "pt_muon": np.linspace(0, 60, 41),
            "abseta_muon": np.linspace(0, 2.4, 25)}
    print("truth input = Pythia z-prior;  data = sideband-subtracted")
    for region in ("jpsi", "psi2s", "ups1s", "z"):
        m0 = RESONANCES[region].mass
        fit = anc["regions"][region]["inclusive"]["fit"]
        sig = fit["sigma"]
        print(f"  {region}: anchor sigma {sig*1000:.1f} MeV, "
              f"signal yield {fit.get('yield_events', float('nan')):.3g}")
        lo, hi = m0 - 6 * sig, m0 + 6 * sig
        d = load_window(lo, hi)
        w = sideband_weights(d["m"], m0, sig)

        zp = load_prior(region)
        if zp is None:
            print(f"  {region}: no prior, skipped")
            continue
        r = sim.dimuon(zp["pt1"], zp["eta1"], zp["phi1"], zp["q1"],
                       zp["pt2"], zp["eta2"], zp["phi2"], zp["q2"])
        s_pair = pair_observables(r["pt1"], r["eta1"], r["phi1"],
                                  r["pt2"], r["eta2"], r["phi2"])
        s_mu = muon_arrays(r)

        n_sig = float(np.sum(w > 0))
        row = {"n_signal_weighted": n_sig, "n_prior": int(zp["pt1"].size)}
        dm = muon_arrays(d)
        for name, dvals, svals, grid, xlab, dwgt in (
                ("pt_pair", d["pt"], s_pair["pt"], bins["pt_pair"],
                 r"$p_T(\mu\mu)$ [GeV/$c$]", w),
                ("pt_muon", dm["pt"], s_mu["pt"], bins["pt_muon"],
                 r"$p_T(\mu)$ [GeV/$c$]", tile_w(w)),
                ("abseta_muon", dm["abseta"], s_mu["abseta"],
                 bins["abseta_muon"], r"$|\eta(\mu)|$", tile_w(w))):
            # weight the data histogram, then compare with the unweighted sim
            hd, _ = np.histogram(dvals, bins=grid, weights=dwgt)
            hs, _ = np.histogram(svals, bins=grid)
            hd = np.clip(hd.astype(float), 0.0, None)
            nd, ns = hd.sum(), hs.sum()
            if nd <= 0 or ns <= 0:
                continue
            frac_d, frac_s = hd / nd, hs / ns
            c = np.cumsum(frac_d) - np.cumsum(frac_s)
            ks = float(np.max(np.abs(c)))
            med_d = float(np.interp(0.5, np.cumsum(frac_d),
                                    0.5 * (grid[:-1] + grid[1:])))
            med_s = float(np.interp(0.5, np.cumsum(frac_s),
                                    0.5 * (grid[:-1] + grid[1:])))
            row[name] = {"ks": ks, "median_data": med_d, "median_sim": med_s,
                         "median_ratio": med_s / med_d if med_d else float("nan")}
            print(f"  {region:6s} {name:12s} KS {ks:5.3f}  "
                  f"median data {med_d:6.2f}  sim {med_s:6.2f}  "
                  f"ratio {med_s/med_d:5.3f}")
        report[region] = row

    # one figure: the sharpest test, the pair pT spectrum for the held-out region
    region = "ups1s"
    m0 = RESONANCES[region].mass
    sig = anc["regions"][region]["inclusive"]["fit"]["sigma"]
    d = load_window(m0 - 6 * sig, m0 + 6 * sig)
    w = sideband_weights(d["m"], m0, sig)
    zp = load_prior(region)
    r = sim.dimuon(zp["pt1"], zp["eta1"], zp["phi1"], zp["q1"],
                   zp["pt2"], zp["eta2"], zp["phi2"], zp["q2"])
    s_pair = pair_observables(r["pt1"], r["eta1"], r["phi1"],
                              r["pt2"], r["eta2"], r["phi2"])
    # weighted data -> resample so the reference plotting routine can be reused
    rng = np.random.default_rng(5)
    pd = d["pt"]
    ww = np.clip(w, 0.0, None)
    keep = rng.random(pd.size) < (ww / max(ww.max(), 1e-9))
    data_s = pd[keep]
    grid = bins["pt_pair"]
    ratio_plot_single(data_s, s_pair["pt"], grid, (grid[0], grid[-1]), (0, 0),
                      (0.4, 1.6), r"$p_T(\mu\mu)$ [GeV/$c$]",
                      "refstyle_spectra_ups1s_pt_pair",
                      label_true="Data (sideband-weighted)",
                      label_pred="Simulator from Pythia prior",
                      logy=False)
    (OUT / "spectra_closure.json").write_text(json.dumps(report, indent=1),
                                              encoding="utf-8")
    print(f"wrote {OUT/'spectra_closure.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
