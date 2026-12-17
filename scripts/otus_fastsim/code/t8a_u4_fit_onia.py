# -*- coding: utf-8 -*-
"""U4 (D51): per-cell anchor fits on the 2012 data with the new likelihood.

onia: Crystal Ball (alpha, n fixed from fsr_v2 simulation) + quadratic
background, binned Poisson likelihood on the data counts.
Upsilon: joint 1S+2S+3S fit, shared alpha/n, sigma_nS = sigma_1S * m_nS/m_1S,
PDG mass spacings, only 1S reported.

The alpha/n values are read from the JSON written by code/t8a_u4_shape.py
(simulation -> B0 -> acceptance, 12 onia cells merged, seed 20261107).

Writes/merges verify/T8a/U4_anchor_fits.json and
work/anchors/anchors_v2_{jpsi,psi2s,ups1s}.csv.

Usage:
    python code/t8a_u4_fit_onia.py [--shape-file PATH] [--out-json PATH]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

if str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\src")) not in sys.path:
    sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\src")))

from otus_fastsim.anchors import cells as grid  # noqa: E402
from otus_fastsim.anchors import fit as af  # noqa: E402

HIST = Path(r"D:\otus_program_data\otus_fastsim\anchors") / "data_hist_v2.npz"
SHAPE = Path(r"D:\otus_program_data\otus_fastsim\anchors") / "shape_params_v2.json"
OUT_JSON = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify") / "T8a" / "U4_anchor_fits.json"
OUT_DIR = Path(r"D:\otus_program_data\otus_fastsim\anchors")
UPSTREAM = {
    "jpsi": Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "tables" / "anchors_jpsi_v1.csv",
    "summary": Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "anchoring" / "summary.json",
}


def load_shapes(path: Path, regions=("jpsi", "psi2s", "ups1s")) -> dict:
    d = json.loads(path.read_text(encoding="utf-8"))
    out = {}
    for reg in regions:
        if reg not in d:
            raise KeyError("shape file %s has no entry %r" % (path, reg))
        out[reg] = (float(d[reg]["alpha"]), float(d[reg]["n"]))
    return out


def fit_cell(region: str, counts: np.ndarray, shapes: dict, fit_range=None):
    alpha, n = shapes[region]
    if region == "ups1s":
        return af.fit_upsilon_joint(counts, alpha=alpha, n=n, fit_range=fit_range)
    key = "ups" if region == "ups1s" else region
    return af.fit_poisson_data(counts, key, alpha=alpha, n=n,
                               background="quadratic", fit_range=fit_range)


def narrow_range(region_key: str, fraction: float = 0.10):
    lo, hi, _ = af.WINDOWS[region_key]
    cut = fraction * (hi - lo)
    return (lo + cut, hi - cut)


def upstream_cells(region: str) -> dict:
    import csv
    out = {}
    if region == "jpsi":
        with open(UPSTREAM["jpsi"], newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                out[(int(row["ieta"]), int(row["ipt"]))] = row
    else:
        summ = json.loads(UPSTREAM["summary"].read_text(encoding="utf-8"))
        for key, sl in summ.get(region, {}).items():
            ie, ip = (int(v) for v in key.split("-"))
            out[(ie, ip)] = sl
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--shape-file", default=str(SHAPE))
    ap.add_argument("--out-json", default=str(OUT_JSON))
    ap.add_argument("--hist", default=str(HIST))
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    ap.add_argument("--regions", default="jpsi,psi2s,ups1s",
                    help="comma-separated subset of the onia regions to fit")
    args = ap.parse_args(argv)
    regions = tuple(r.strip() for r in args.regions.split(",") if r.strip())

    shapes = load_shapes(Path(args.shape_file), regions)
    z = np.load(args.hist)
    out_path = Path(args.out_json)
    data = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    data.setdefault("cells", {})
    data.setdefault("stability", {})
    model = data.setdefault("model", {})
    model["onia"] = {
        "shape": "Crystal Ball (low-mass tail), alpha and n fixed globally per resonance",
        "background": "quadratic",
        "objective": "binned Poisson deviance on data counts",
        "windows": {r: list(af.WINDOWS[r]) for r in ("jpsi", "psi2s", "ups")},
        "alpha_n_source": str(Path(args.shape_file)),
        "alpha_n": {r: {"alpha": shapes[r][0], "n": shapes[r][1]}
                    for r in regions},
    }
    model["upsilon_joint"] = {
        "states": ["1S", "2S", "3S"],
        "shared": ["alpha", "n"],
        "sigma_ratio": "sigma_nS = sigma_1S * m_nS / m_1S (fixed)",
        "mass_spacing": "PDG",
        "reported": "1S only",
    }

    t0 = time.time()
    rows = []
    for region in regions:
        hist = z["hist_%s" % ("ups" if region == "ups1s" else region)]
        reg_cells = {}
        for (ieta, ipt) in grid.ONIA_CELLS:
            idx = int(grid.cell_index(ieta, ipt))
            label = grid.cell_label(ieta, ipt)
            counts = hist[idx]
            n_win = float(counts.sum())
            entry = {"ieta": ieta, "ipt": ipt, "n_window": n_win}
            if n_win < 500:
                entry.update({"converged": False, "at_bound": [], "reason": "n_window<500"})
                reg_cells[label] = entry
                continue
            try:
                res = fit_cell(region, counts, shapes)
                narrow = fit_cell(region, counts, shapes,
                                  fit_range=narrow_range("ups" if region == "ups1s" else region))
                entry.update({
                    "converged": res.converged,
                    "at_bound": [k for k, v in res.at_bound.items() if v],
                    "nominal": res.as_dict(),
                    "narrow": narrow.as_dict(),
                })
                p = dict(zip(res.names, res.params))
                e = dict(zip(res.names, res.errors))
                entry["yield_1S"] = res.yields.get("1S", res.yields.get("signal"))
                rows.append({
                    "region": region, "cell": label, "ieta": ieta, "ipt": ipt,
                    "n_window": n_win,
                    "mu_MeV": p.get("mu", p.get("mu_1S")) * 1e3,
                    "mu_err_MeV": e.get("mu", e.get("mu_1S")) * 1e3,
                    "sigma_MeV": p.get("sigma", p.get("sigma_1S")) * 1e3,
                    "sigma_err_MeV": e.get("sigma", e.get("sigma_1S")) * 1e3,
                    "chi2_ndf": res.chi2_ndf, "converged": res.converged,
                    "at_bound": ";".join(k for k, v in res.at_bound.items() if v),
                })
            except Exception as exc:  # noqa: BLE001 - recorded, not swallowed
                entry.update({"converged": False, "error": "%s: %s" % (type(exc).__name__, exc)})
            reg_cells[label] = entry
            if entry.get("converged"):
                pn = entry["nominal"]["params"]
                mu_key = "mu_1S" if region == "ups1s" else "mu"
                sg_key = "sigma_1S" if region == "ups1s" else "sigma"
                msg = "mu=%.4f sig=%.4f chi2/ndf=%.2f" % (
                    pn[mu_key] * 1e3, pn[sg_key] * 1e3, entry["nominal"]["chi2_ndf"])
            else:
                msg = entry.get("error", entry.get("reason"))
            print("%-6s %-6s n=%9.0f -> %s" % (region, label, n_win, msg))
        data["cells"][region] = reg_cells
        # stability comparison per cell
        stab = {}
        for label, entry in reg_cells.items():
            if entry.get("converged") and entry.get("narrow"):
                mk = "mu_1S" if region == "ups1s" else "mu"
                sk = "sigma_1S" if region == "ups1s" else "sigma"
                stab[label] = {
                    "d_mu_MeV": (entry["narrow"]["params"][mk] - entry["nominal"]["params"][mk]) * 1e3,
                    "d_sigma_MeV": (entry["narrow"]["params"][sk] - entry["nominal"]["params"][sk]) * 1e3,
                    "narrow_converged": entry["narrow"]["converged"],
                }
        data["stability"][region] = stab

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for region in regions:
        sub = [r for r in rows if r["region"] == region]
        path = out_dir / ("anchors_v2_%s.csv" % region)
        cols = ["cell", "ieta", "ipt", "n_window", "mu_MeV", "mu_err_MeV",
                "sigma_MeV", "sigma_err_MeV", "chi2_ndf", "converged", "at_bound"]
        with open(path, "w", newline="", encoding="utf-8") as fh:
            import csv as _csv
            w = _csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            for r in sub:
                w.writerow({k: r[k] for k in cols})
        print("wrote", path)
    print("wall %.1f s -> %s" % (time.time() - t0, out_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())