
# -*- coding: utf-8 -*-
"""T8a-r2 W3: fit the 1S+2S+3S prediction per Upsilon cell and compare with the data table."""
import json, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\src")))
from otus_fastsim.anchors import fit as af   # noqa: E402

ALPHA = 1.3818328211835402
N = 29.853843142828072
FIT_LO, FIT_HI = 9.10, 9.86


def as_map(res):
    p = res.params
    if isinstance(p, dict):
        return dict(p)
    return dict(zip(res.names, np.asarray(p, float)))


def slice_window(edges, lo, hi):
    return slice(int(round((lo - edges[0]) / (edges[1] - edges[0]))),
                 int(round((hi - edges[0]) / (edges[1] - edges[0]))))


def main():
    t0 = time.time()
    out = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify") / "T8a-r2"
    out.mkdir(parents=True, exist_ok=True)
    spec = json.loads((Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify") / "T8a" / "U4_anchor_fits.json").read_text(encoding="utf-8"))
    cells = spec["cells"]["ups1s"]
    v8 = json.loads((Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify") / "T8a-r" / "V8_uncorrected.json").read_text(encoding="utf-8"))

    hist = {}
    for comp in ("1S", "2S", "3S"):
        for var in ("plain", "massratio"):
            p = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\t8a_r2_w3_hist") / ("ups1s_%s_%s.npz" % (comp, var))
            if p.exists():
                hist[(comp, var)] = np.load(p)
    edges = hist[("1S", "plain")]["edges"]
    x = 0.5 * (edges[:-1] + edges[1:])
    bw = float(edges[1] - edges[0])
    sl = slice_window(edges, FIT_LO, FIT_HI)

    rows = {}
    for label, info in sorted(cells.items()):
        nom = info.get("nominal", {})
        params, errors = nom.get("params"), nom.get("errors")
        if not params:
            continue
        sig = float(params.get("sigma_1S", float("nan")))
        errs = [float(errors.get(k, float("nan"))) for k in ("mu_1S", "sigma_1S")] if errors else [float("nan")] * 2
        usable = bool(np.isfinite(sig) and np.isfinite(errs[0]) and np.isfinite(errs[1])
                      and 0.01 < sig < 0.5 and abs(float(params["mu_1S"]) - 9.4603) < 0.1)
        yields = nom.get("yields", {})
        cell_id = int(info["ieta"]) * 5 + int(info["ipt"])
        mu_d = float(params["mu_1S"]); sg_d = float(params["sigma_1S"])
        mu_er = float(errors.get("mu_1S", float("nan"))); sg_er = float(errors.get("sigma_1S", float("nan")))
        b0 = float(params.get("b0", 0.0)); b1 = float(params.get("b1", 0.0)); b2 = float(params.get("b2", 0.0))
        x0 = float(np.mean(x))
        bkg = b0 + b1 * (x - x0) + b2 * (x - x0) ** 2
        entry = {"label": label, "ieta": info["ieta"], "ipt": info["ipt"], "cell": cell_id,
                 "n_window": info.get("n_window"), "usable": usable,
                 "data": {"mu_MeV": mu_d * 1e3, "sigma_MeV": sg_d * 1e3,
                          "mu_err_MeV": mu_er * 1e3, "sigma_err_MeV": sg_er * 1e3,
                          "chi2_ndf": nom.get("chi2_ndf")},
                 "yields_counts": {k: float(v) / bw for k, v in yields.items()},
                 "yields_GeV": {k: float(v) for k, v in yields.items()},
                 "background_params": {"b0": b0, "b1": b1, "b2": b2, "x0": x0}}
        plain_vec = None
        for var in ("plain", "massratio"):
            pred = bkg.copy()
            for comp in ("1S", "2S", "3S"):
                hkey = (comp, "plain" if comp == "1S" else var)
                h = hist[hkey]["hist"][cell_id] if hkey in hist else None
                if h is None:
                    continue
                s = h.sum()
                if s <= 0:
                    continue
                pred = pred + (h / s) * entry["yields_counts"].get(comp, 0.0)
            res = af.multi_start(af.fit_upsilon_joint, pred, alpha=ALPHA, n=N,
                                 sigma0s=(0.05, 0.10, 0.20, 0.30), tag="w3_" + label)
            method = "multi_start"
            if plain_vec is not None:
                seeded = af.fit_upsilon_joint(pred, alpha=ALPHA, n=N,
                                              sigma0=float(plain_vec[4]), p0=plain_vec,
                                              tag="w3seed_" + label)
                if np.isfinite(seeded.objective) and seeded.objective < res.objective:
                    res = seeded
                    method = "seeded_from_plain"
            p = as_map(res)
            entry["pred_" + var] = {
                "kind": res.kind, "converged": bool(res.converged), "chi2_ndf": float(res.chi2_ndf),
                "params": {k: float(v) for k, v in p.items()},
                "sigma0_best": res.extra.get("sigma0_best"), "at_bound": dict(res.at_bound),
                "method": method, "objective": float(res.objective),
                "rel_mu_pct": 100.0 * (float(p["mu_1S"]) - mu_d) / mu_d,
                "rel_sigma_pct": 100.0 * (float(p["sigma_1S"]) - sg_d) / sg_d,
            }
            if var == "plain":
                plain_vec = np.array([float(p[k]) for k in res.names], float)
        old = v8.get("regions", {}).get("ups1s", {}).get("cells", {}).get(label, {})
        entry["v8_1S_only"] = {"rel_mu_pct": old.get("rel", {}).get("bkg", {}).get("rel_mu_pct"),
                               "rel_sigma_pct": old.get("rel", {}).get("bkg", {}).get("rel_sigma_pct")}
        entry["d20_item4_pp"] = (entry["pred_massratio"]["rel_sigma_pct"] - entry["pred_plain"]["rel_sigma_pct"]
                                 if "pred_massratio" in entry and "pred_plain" in entry else None)
        rows[label] = entry

    used = {k: v for k, v in rows.items() if v["usable"]}
    def rng(key, field):
        vals = [v[key][field] for v in used.values() if key in v]
        return [float(np.min(vals)), float(np.max(vals)), float(np.mean(vals))] if vals else None
    summary = {
        "n_cells_total": len(rows), "n_cells_usable": len(used),
        "pred_plain": {"rel_mu": rng("pred_plain", "rel_mu_pct"), "rel_sigma": rng("pred_plain", "rel_sigma_pct")},
        "pred_massratio": {"rel_mu": rng("pred_massratio", "rel_mu_pct"),
                           "rel_sigma": rng("pred_massratio", "rel_sigma_pct")},
        "v8_1S_only": {"rel_mu": rng("v8_1S_only", "rel_mu_pct"), "rel_sigma": rng("v8_1S_only", "rel_sigma_pct")},
        "d20_item4_pp": [float(np.min([v["d20_item4_pp"] for v in used.values() if v["d20_item4_pp"] is not None])),
                         float(np.max([v["d20_item4_pp"] for v in used.values() if v["d20_item4_pp"] is not None]))],
    }
    payload = {"task": "T8a-r2", "step": "W3", "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
               "settings": {"alpha": ALPHA, "n": N, "fit_window_GeV": [FIT_LO, FIT_HI],
                            "hist_window_GeV": [float(edges[0]), float(edges[-1])], "bin_width": bw,
                            "normalisation": "per-cell signal yields from the data joint fit (yields / bin width), "
                                             "background b0+b1*dx+b2*dx^2 fixed from the same fit",
                            "components": {"1S": 9.4603, "2S": 10.02326, "3S": 10.3552},
                            "kernel": "1S kernel for all components; 2S/3S 1-x scaled by ln(m_nS^2/m_mu^2)/ln(m_1S^2/m_mu^2) (approximation)",
                            "massratio_variant": "2S/3S truth pT multiplied by m_nS/m_1S before rebuild_at_mass_4vec"},
               "cells": rows, "summary": summary, "wall_s": round(time.time() - t0, 1)}
    (out / "W3_upsilon_full.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    for k, v in rows.items():
        if v["usable"]:
            print(k, "plain mu%+.3f sig%+.3f | mr mu%+.3f sig%+.3f | v8 sig%+.3f | d20(4) %.3f pp"
                  % (v["pred_plain"]["rel_mu_pct"], v["pred_plain"]["rel_sigma_pct"],
                     v["pred_massratio"]["rel_mu_pct"], v["pred_massratio"]["rel_sigma_pct"],
                     v["v8_1S_only"]["rel_sigma_pct"], v["d20_item4_pp"]))
        else:
            print(k, "unusable", v["data"])
    print(json.dumps(summary, indent=2), "wall", payload["wall_s"])


if __name__ == "__main__":
    main()
