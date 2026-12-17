"""Per-slice diagnostic for the family histogram estimator under FSR (I7).

For one FSR-family seed, rebuild the held-out simulated mass histograms with
the same smearing and background treatment as the fit, then record the fitted
widths, the histogram ratio, the soft-width ratio, and the fraction of counts
outside +/-3 sigma of the fitted peak for data and simulation.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

from ml import fsr as fsr_mod  # noqa: E402
from ml.fit_anchors_v2 import TruthMixture  # noqa: E402
from ml.rochester_baseline_matched import (BB, HISTS, _data_hist,  # noqa: E402
                                           _smear)
from ml.validate_perbin import fit_peak  # noqa: E402
from validate_hist import ANCHOR_FIT  # noqa: E402
from otus_core import RESONANCES  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--family", default=str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "fsr_family_round8_nominal.json"))
    ap.add_argument("--rows", default=str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "fsr_family_round8_nominal_rows.json"))
    ap.add_argument("--kernel", default=str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "fsr_kernel_round8_nominal.json"))
    ap.add_argument("--seed", type=int, default=12)
    ap.add_argument("--out", default=str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "fsr_family_hist_diagnostic.json"))
    ap.add_argument("--plot", default="psi2s:0:1,psi2s:1:1,ups1s:1:1",
                    help="comma-separated region:ieta:ipt slices to draw")
    ap.add_argument("--figdir", default=str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "figures" / "round8"))
    args = ap.parse_args()
    want = set()
    for item in args.plot.split(","):
        r_, e_, p_ = item.split(":")
        want.add((r_, int(e_), int(p_)))

    doc = json.loads(Path(args.family).read_text(encoding="utf-8"))
    kernel = fsr_mod.load_kernel(args.kernel)
    fit = [f for f in doc["fits"] if int(f["seed"]) == args.seed][0]
    p = np.array([fit["params"][k] for k in ("a0", "eta_slope", "b_per_GeV", "sigma_eta", "sigma_phi")])
    rows = {int(s["seed"]): s["rows"] for s in json.loads(Path(args.rows).read_text(encoding="utf-8"))["seeds"]}[args.seed]
    soft = {(r["region"], r["ieta"], r["ipt"]): r.get("soft_fit") for r in rows}

    common = {r: [(x["ieta"], x["ipt"]) for x in json.loads(BB.read_text(encoding="utf-8"))["cells"]["roch-full"][r]]
              for r in ("psi2s", "ups1s")}
    out = {"family": args.family, "seed": args.seed, "kernel": args.kernel, "regions": {}}
    art = {}
    for region in ("psi2s", "ups1s"):
        tm = TruthMixture(region, 60000, 0, "cpu", fsr_kernel=kernel)
        rng = np.random.default_rng(args.seed)
        m, flat, _ = _smear(tm, p, rng)
        dh = _data_hist(region)
        m0 = RESONANCES[region].mass
        hraw = np.load(HISTS)[f"h_{region}"]
        recs = []
        for b in common[region]:
            sel = flat == (b[0] * 5 + b[1])
            if int(sel.sum()) < 1500 or b not in dh:
                continue
            d = dh[b]
            hs = np.histogram(m[sel], bins=d["edges"])[0].astype(np.float64)
            hs = hs * (d["signal"] / hs.sum()) + d["bkg"]
            fs = fit_peak(hs, d["centers"], *ANCHOR_FIT[region], m0)
            fd = d["fd"]
            if fs is None:
                continue
            def tail(h, centers, mu, sig):
                inside = (centers >= mu - 3 * sig) & (centers <= mu + 3 * sig)
                tot = float(h.sum())
                return float(h[~inside].sum() / tot) if tot > 0 else None
            recs.append({
                "ieta": b[0], "ipt": b[1],
                "ratio_hist": float(fs["sigma"] / fd["sigma"]),
                "ratio_soft": soft.get((region, b[0], b[1])),
                "sigma_sim_hist_MeV": float(fs["sigma"] * 1000),
                "sigma_data_hist_MeV": float(fd["sigma"] * 1000),
                "mu_sim_hist_MeV": float(fs["mu"] * 1000),
                "mu_data_hist_MeV": float(fd["mu"] * 1000),
                "tail3_sim_pct": 100 * tail(hs, d["centers"], fs["mu"], fs["sigma"]),
                "tail3_data_pct": 100 * tail(hraw[:, b[0], b[1]].astype(float),
                                             d["centers"], fd["mu"], fd["sigma"]),
                "n_sim": int(sel.sum()),
                "n_data": int(hraw[:, b[0], b[1]].sum()),
            })
            if (region, b[0], b[1]) in want:
                art[(region, b[0], b[1])] = dict(
                    x=d["centers"], data=hraw[:, b[0], b[1]].astype(float),
                    sim=hs, fd=fd, fs=fs, bkg=d["bkg"], ratio=float(fs["sigma"] / fd["sigma"]))
        out["regions"][region] = recs
        ratios = np.array([r["ratio_hist"] for r in recs])
        print(region, "slices", len(recs), "median hist", round(float(np.median(ratios)), 4),
              "pass", int(np.sum(np.abs(ratios - 1) <= 0.10)))
    Path(args.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("wrote", args.out)

    if art:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        figdir = Path(args.figdir)
        figdir.mkdir(parents=True, exist_ok=True)
        for (region, ie, ip), a in sorted(art.items()):
            x = np.asarray(a["x"]); data = a["data"]; sim = a["sim"]
            fd = a["fd"]; fs = a["fs"]; bkg = a["bkg"]
            fd_curve = fd["A"] * np.exp(-0.5 * ((x - fd["mu"]) / fd["sigma"]) ** 2) + bkg
            fs_curve = fs["A"] * np.exp(-0.5 * ((x - fs["mu"]) / fs["sigma"]) ** 2) + bkg
            fig, (ax, br) = plt.subplots(2, 1, figsize=(6.4, 4.6), sharex=True,
                                         gridspec_kw={"height_ratios": [3, 1]})
            ax.errorbar(x, data, yerr=np.sqrt(np.maximum(data, 1)), fmt="o", ms=2.5,
                        color="black", label="data")
            ax.step(x, sim, where="mid", color="C0", lw=1.0, label="sim (FSR, scaled)")
            ax.plot(x, fd_curve, "r--", lw=1.0, label="data fit")
            ax.plot(x, fs_curve, "b:", lw=1.0, label="sim fit")
            ax.set_ylabel("pairs / bin")
            ax.legend(fontsize=7, frameon=False)
            ax.set_title(f"{region} |eta| {ie} pT {ip}: ratio {a['ratio']:.3f}")
            with np.errstate(divide="ignore", invalid="ignore"):
                r = np.where(data > 0, sim / data, np.nan)
            br.axhline(1.0, color="grey", lw=0.8)
            br.plot(x, r, "o", ms=2.5, color="C0")
            br.set_ylim(0.2, 1.8)
            br.set_xlabel("m (GeV)")
            br.set_ylabel("sim/data")
            fig.tight_layout()
            stem = f"i7_hist_{region}_eta{ie}_pt{ip}"
            fig.savefig(figdir / f"{stem}.png", dpi=140)
            fig.savefig(figdir / f"{stem}.pdf")
            plt.close(fig)
            print("wrote", figdir / f"{stem}.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
