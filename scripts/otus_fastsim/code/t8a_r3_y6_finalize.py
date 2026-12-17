# -*- coding: utf-8 -*-
"""Y6 finalize: enrich verify/T8a-r3/Y6_estimators.json with Lead-requested fields.

Adds, without touching the estimator fits themselves:
  * per M1/M2 estimator, the M0-model width refitted inside the SAME truncated
    window and the bridged sensitivities that use it as denominator;
  * provenance for the Z S_FSR (authoritative Y4 Z4_s steps when present,
    provisional kernel-level Z2b_s steps otherwise, replica kept separate);
  * data_stat provenance and the V3 scale factors actually applied;
  * y4_closure rebuilt strictly from verify/T8a-r3/Y4_ladder.json (S5 / Z4) with
    pending_y4 where absent, driver-level numbers kept under auxiliary_replica;
  * finalize_hint listing the exact Y4 JSON fields to read on the next run.
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

P = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\src"))
sys.path.insert(0, os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim\code"))

from otus_fastsim.anchors import fit as anchorfit  # noqa: E402
import t8a_r3_y6 as Y6  # noqa: E402
import t8a_r3_ladder_onia as LON  # noqa: E402

VDIR = os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify", "T8a-r3")
HIST = os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\t8a_r3_y6y7")
EST = ("M0", "M1", "M2")


def sha256(path):
    if not os.path.exists(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(path):
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def fit_m0_in_window(region, counts, sumw2, alpha, nn, lo, hi):
    """M0 signal model refitted on the same truncated window as M1/M2."""
    if region == "ups":
        i0, i1 = LON.ups_slice_indices()
        c = np.asarray(counts, dtype=np.float64)[i0:i1]
        v = np.asarray(sumw2, dtype=np.float64)[i0:i1]
        return anchorfit.multi_start(
            anchorfit.fit_weighted_sim, c, v, "ups1s",
            alpha=Y6.ALPHA_UPS[0], n=Y6.ALPHA_UPS[1],
            background="quadratic", fit_range=(lo, hi),
            sigma0s=(0.02, 0.05, 0.10, 0.20), statistic="pearson")
    if region == "z":
        return anchorfit.multi_start(
            anchorfit.fit_weighted_sim, counts, sumw2, "z",
            alpha=1.0, n=1.0, background="exponential", fit_range=(lo, hi),
            sigma0s=(0.5, 1.0, 1.5, 2.0, 3.0), statistic="pearson")
    return anchorfit.multi_start(
        anchorfit.fit_weighted_sim, counts, sumw2, region,
        alpha=alpha, n=nn, background="quadratic", fit_range=(lo, hi),
        sigma0s=(0.02, 0.05, 0.10, 0.20), statistic="pearson")


def windows_for(region, mu0, sigma0):
    win = Y6.region_window(region)
    if region == "z":
        m1 = (86.0, 96.0)
    else:
        m1 = (mu0 - 1.5 * sigma0, mu0 + 1.5 * sigma0)
    m2 = (mu0 - 0.5 * sigma0, mu0 + 3.0 * sigma0)
    out = {}
    for key, (lo, hi) in (("M1", m1), ("M2", m2)):
        out[key] = (max(lo, win[0]), min(hi, win[1]))
    return out


def y4_sigma(steps, name):
    step = steps.get(name) or {}
    f = step.get("fit_0p02") or {}
    return f.get("sigma")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", default=os.path.join(VDIR, "Y6_estimators.json"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--skip-sha", action="store_true")
    args = ap.parse_args(argv)
    out_path = args.out or args.input
    t0 = time.time()
    doc = load_json(args.input)
    if doc is None:
        raise SystemExit("missing " + args.input)

    for region, res in doc["resonances"].items():
        hp = os.path.join(HIST, "y6_hists_%s.npz" % region)
        d = np.load(hp)
        cell_ids = np.asarray(res["cell_ids"], dtype=np.int64)
        h = d["s0__hist"][cell_ids].sum(axis=0)
        v = d["s0__sumw2"][cell_ids].sum(axis=0)
        m0 = res["merged_fits"]["s0"]["M0"]
        if region in ("jpsi", "psi2s"):
            _sig, alpha, nn = LON.load_sigmas(region)
        elif region == "ups":
            alpha, nn = Y6.ALPHA_UPS
        else:
            alpha, nn = 1.0, 1.0
        windows = windows_for(region, m0["mu"], m0["sigma"])
        wc = {}
        for est in ("M1", "M2"):
            lo, hi = windows[est]
            r = fit_m0_in_window(region, h, v, alpha, nn, lo, hi)
            sig_win = float(r.params[2])
            sens = res["sensitivity"][est]
            s0_est = float(sens["sigma_s0"])
            rec = {
                "window": [float(lo), float(hi)],
                "estimator_sigma_in_window": s0_est,
                "M0_model_refit_in_window": {
                    "mu": float(r.params[1]),
                    "sigma": sig_win,
                    "sigma_err": (None if not np.isfinite(r.errors[2])
                                  else float(r.errors[2])),
                    "chi2_ndf": float(r.chi2_ndf),
                    "converged": bool(r.converged),
                    "model": ("CB(alpha,n)+quadratic" if region != "z"
                              else "Voigt(gamma=Gamma_Z/2 fixed)+exponential"),
                },
                "ratio_to_M0_in_window": (s0_est / sig_win if sig_win else None),
                "S_FSR_bridged": (sens["S_FSR"] * s0_est / sig_win
                                  if sig_win else None),
                "S_res_bridged": (sens["S_res"] * s0_est / sig_win
                                  if sig_win else None),
                "ratio_bridged": sens.get("ratio"),
                "note": ("M1/M2 widths are truncated-window fits; they are not "
                         "directly comparable with the M0 full-window width. "
                         "The bridged values renormalise the M1/M2 sensitivity "
                         "by the M0 width refitted inside the same window."),
            }
            wc[est] = rec
            sens["sigma_window"] = s0_est
            sens["sigma_M0_in_window"] = sig_win
            sens["ratio_to_M0_in_window"] = rec["ratio_to_M0_in_window"]
            sens["S_FSR_bridged"] = rec["S_FSR_bridged"]
            sens["S_res_bridged"] = rec["S_res_bridged"]
        res["windowed_comparison"] = wc

        # data_stat provenance
        ds = res.get("data_stat")
        if ds:
            per_est = {}
            for est in EST:
                vals = [ds["per_cell"][lab][est].get("scale")
                        for lab in ds["per_cell"]
                        if ds["per_cell"][lab][est].get("scale") is not None]
                per_est[est] = {
                    "n_cells_used": ds["merged"][est].get("n_cells"),
                    "v3_scale_min": (min(vals) if vals else None),
                    "v3_scale_max": (max(vals) if vals else None),
                }
            if region in ("jpsi", "psi2s"):
                anchor_src = ("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V2_alpha_n.json "
                              "data_tables.<region>.cells.<label>.nominal.params.sigma")
            elif region == "ups":
                anchor_src = ("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a/U4_anchor_fits.json "
                              "cells.ups1s.<label>.nominal.params.sigma_1S")
            else:
                anchor_src = "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V3_z_errors.json cells[].sigma_MeV"
            ds["source"] = {
                "data_histograms": "D:/otus_program_data/otus_fastsim/anchors/data_hist_v2.npz field hist_<region>",
                "anchor_table": anchor_src,
                "v3_rule_reference": ("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V3_z_errors.json: "
                                      "sigma_scaled = sigma * max(1, sqrt(chi2/ndf)); "
                                      "model unchanged"),
                "local_rule": ("per cell sigma_err * max(1, sqrt(chi2_ndf)); "
                               "merged = 1/sqrt(sum(1/e_i^2))"),
                "scale_factors": per_est,
                "scale_location": "data_stat.per_cell.<label>.<est>.scale",
            }

    # ---- Z S_FSR provenance ------------------------------------------------
    zpath = os.path.join(VDIR, "Y4_ladder_z.json")
    y4z = load_json(zpath)
    zsteps = (y4z or {}).get("steps") or {}
    zres = doc["resonances"].get("z")
    if zres is not None:
        auth = {
            "source_file": "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r3/Y4_ladder_z.json",
            "source_sha256": (None if args.skip_sha else sha256(zpath)),
            "y4_status": (y4z or {}).get("status"),
        }
        s_lo, s_0, s_hi = (y4_sigma(zsteps, "Z4_s-0.1"), y4_sigma(zsteps, "Z4"),
                           y4_sigma(zsteps, "Z4_s+0.1"))
        if None not in (s_lo, s_0, s_hi):
            auth.update({
                "status": "from_y4",
                "step_level": "Z4 (nominal E chain, s scan)",
                "sigma_s-0.1": float(s_lo),
                "sigma_s0": float(s_0),
                "sigma_s+0.1": float(s_hi),
                "S_FSR": float((s_hi - s_lo) / 0.2 / s_0),
                "S_res": None,
                "S_res_note": ("Y4 has no Z res105 step; S_res stays the replica "
                               "value in resonances.z.sensitivity.M0.S_res"),
            })
        else:
            auth.update({
                "status": "pending_y4",
                "step_level": "Z4 (nominal E chain, s scan)",
                "missing_steps": [n for n, s in (("Z4_s-0.1", s_lo),
                                                 ("Z4", s_0),
                                                 ("Z4_s+0.1", s_hi)) if s is None],
                "S_FSR": None,
            })
            p_lo, p_0, p_hi = (y4_sigma(zsteps, "Z2b_s-0.1"),
                               y4_sigma(zsteps, "Z2b"),
                               y4_sigma(zsteps, "Z2b_s+0.1"))
            if None not in (p_lo, p_0, p_hi):
                auth["provisional"] = {
                    "step_level": ("Z2b (kernel-level step only; NOT the nominal "
                                   "Z4 chain)"),
                    "sigma_s-0.1": float(p_lo),
                    "sigma_s0": float(p_0),
                    "sigma_s+0.1": float(p_hi),
                    "S_FSR": float((p_hi - p_lo) / 0.2 / p_0),
                    "note": ("Z4_s-0.1 / Z4_s+0.1 absent from Y4_ladder_z.json; "
                             "this provisional value is kernel-level and must "
                             "be replaced by the finalize_hint re-run."),
                }
        sens0 = zres["sensitivity"]["M0"]
        auth["auxiliary_replica"] = {
            "sigma_s-0.1": float(sens0["sigma_s-0.1"]),
            "sigma_s0": float(sens0["sigma_s0"]),
            "sigma_s+0.1": float(sens0["sigma_s+0.1"]),
            "sigma_res105": float(sens0["sigma_res105"]),
            "S_FSR": float(sens0["S_FSR"]),
            "S_res": float(sens0["S_res"]),
            "ratio": (None if sens0["ratio"] is None else float(sens0["ratio"])),
            "note": ("Our keyed-chain replica of the Z4 estimator; it reproduces "
                     "Y4 Z4 s=0 width to <1e-6 GeV. Not authoritative."),
        }
        zres["s_fsr_authoritative"] = auth
        sens0["S_FSR_authoritative_status"] = auth["status"]
        sens0["S_FSR_replica"] = float(sens0["S_FSR"])

    # ---- closure deviation from Y4_ladder.json -----------------------------
    y4path = os.path.join(VDIR, "Y4_ladder.json")
    y4 = load_json(y4path)
    onia = {}
    zcl = {}
    if y4 is not None:
        for region in ("jpsi", "psi2s", "ups"):
            blk = (y4.get("onia") or {}).get(region) or {}
            rows = ((blk.get("table") or {}).get("rows") or [])
            hit = next((r for r in rows if r.get("step") == "S5"), None)
            if hit is not None and hit.get("rel_sigma_pct") is not None:
                onia[region] = {
                    "status": "from_y4_ladder_json",
                    "rel_mu_pct": hit.get("rel_mu_pct"),
                    "rel_sigma_pct": hit.get("rel_sigma_pct"),
                    "chi2_ndf": hit.get("chi2_ndf"),
                    "source": ("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r3/Y4_ladder.json "
                               "onia.%s.table.rows[step==S5]" % region),
                }
            else:
                onia[region] = {"status": "pending_y4"}
        zblk = y4.get("z") or {}
        zrows = ((zblk.get("table") or {}).get("rows") or [])
        zh = next((r for r in zrows if r.get("step") == "Z4"), None)
        if zh is not None and zh.get("rel_sigma_pct") is not None:
            zcl = {
                "status": "from_y4_ladder_json",
                "rel_mu_pct": zh.get("rel_mu_pct"),
                "rel_sigma_pct": zh.get("rel_sigma_pct"),
                "chi2_ndf": zh.get("chi2_ndf"),
                "source": "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r3/Y4_ladder.json z.table.rows[step==Z4]",
            }
        else:
            zcl = {"status": "pending_y4"}
    else:
        onia = {r: {"status": "pending_y4"} for r in ("jpsi", "psi2s", "ups")}
        zcl = {"status": "pending_y4"}

    aux = {}
    upath = os.path.join(VDIR, "Y4_ladder_ups_nominal.json")
    udoc = load_json(upath)
    if udoc is not None:
        s5 = (udoc.get("steps") or {}).get("S5") or {}
        aux["ups_S5_driver"] = {
            "rel_mu_pct": s5.get("rel_mu_pct"),
            "rel_sigma_pct": s5.get("rel_sigma_pct"),
            "chi2_ndf": s5.get("chi2_ndf"),
            "sigma_MeV": s5.get("sigma_MeV"),
            "n_entries": s5.get("n_entries"),
            "source_file": "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r3/Y4_ladder_ups_nominal.json",
            "source_sha256": (None if args.skip_sha else sha256(upath)),
            "note": "auxiliary only; not the Y4_ladder.json aggregated value",
        }
    if y4z is not None:
        f_o = ((y4z.get("steps") or {}).get("O") or {}).get("fit_0p02") or {}
        f_z = ((y4z.get("steps") or {}).get("Z4") or {}).get("fit_0p02") or {}
        if f_o and f_z:
            aux["z_Z4_vs_O_driver"] = {
                "rel_mu_pct": 100.0 * (f_z["mu"] - f_o["mu"]) / f_o["mu"],
                "rel_sigma_pct": (100.0 * (f_z["sigma"] - f_o["sigma"])
                                  / f_o["sigma"]),
                "chi2_ndf_Z4": f_z.get("chi2_ndf"),
                "source_file": "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r3/Y4_ladder_z.json",
                "source_sha256": (None if args.skip_sha else sha256(zpath)),
                "note": "auxiliary only; Y4_ladder.json z table is authoritative",
            }

    doc["y4_closure"] = {
        "status": {
            "onia": {r: onia[r]["status"] for r in onia},
            "z": zcl["status"],
        },
        "onia": onia,
        "z": zcl,
        "auxiliary_replica": aux,
        "source_files": {
            "Y4_ladder.json": {"path": "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r3/Y4_ladder.json",
                               "sha256": (None if args.skip_sha
                                          else sha256(y4path)),
                               "exists": y4 is not None},
            "Y4_ladder_z.json": {"path": "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r3/Y4_ladder_z.json",
                                 "sha256": (None if args.skip_sha
                                            else sha256(zpath))},
        },
        "note": ("(d) is read exclusively from Y4_ladder.json (S5 for the three "
                 "onia states, Z4 for Z). Missing entries stay pending_y4 and may "
                 "not be replaced by T8a-r2 numbers; driver-level Y4 files are "
                 "kept separately under auxiliary_replica."),
    }

    doc["finalize_hint"] = {
        "script": "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/t8a_r3_y6_finalize.py",
        "command": ("C:\\Users\\AhrixMarin\\Desktop\\otus_program\\.venv\\Scripts\\python.exe "
                    "code\\t8a_r3_y6_finalize.py --input "
                    "C:\\Users\\AhrixMarin\\Desktop\\otus_program\\studies\\otus_fastsim\\verify\\T8a-r3\\Y6_estimators.json"),
        "reads": {
            "z_S_FSR_M0": [
                "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r3/Y4_ladder_z.json: steps.Z4_s-0.1.fit_0p02.sigma",
                "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r3/Y4_ladder_z.json: steps.Z4_s+0.1.fit_0p02.sigma",
                "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r3/Y4_ladder_z.json: steps.Z4.fit_0p02.sigma",
            ],
            "z_S_FSR_fallback": [
                "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r3/Y4_ladder_z.json: steps.Z2b_s-0.1.fit_0p02.sigma",
                "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r3/Y4_ladder_z.json: steps.Z2b_s+0.1.fit_0p02.sigma",
                "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r3/Y4_ladder_z.json: steps.Z2b.fit_0p02.sigma",
            ],
            "closure_onia_S5": [
                "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r3/Y4_ladder.json: "
                "onia.<jpsi|psi2s|ups>.table.rows[step==S5].rel_mu_pct / rel_sigma_pct",
            ],
            "closure_z_Z4": [
                "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r3/Y4_ladder.json: "
                "z.table.rows[step==Z4].rel_mu_pct / rel_sigma_pct",
            ],
        },
        "behaviour": ("Re-running this script after the Y4 aggregation lands "
                      "replaces the pending_y4 markers with the stored Y4 numbers "
                      "and nothing else; no Y4 output is refitted."),
    }

    doc["finalized_at_local"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    doc["finalize_wall_s"] = round(time.time() - t0, 3)
    doc.setdefault("notes", []).append(
        "finalize pass: windowed M0 widths for M1/M2, Z S_FSR provenance, "
        "data_stat provenance, Y4 closure pending_y4 where absent")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, ensure_ascii=False, indent=1, allow_nan=True)
    print("wrote", out_path, "bytes", os.path.getsize(out_path))
    print("sha256", sha256(out_path))
    for region, res in doc["resonances"].items():
        print("--", region, "y4:", res.get("y4_closure", {}))
        for est in ("M1", "M2"):
            wc = res["windowed_comparison"][est]
            print("   %s window %s sigma_est %.6g sigma_M0win %.6g ratio %.4f"
                  % (est, [round(x, 4) for x in wc["window"]],
                     wc["estimator_sigma_in_window"],
                     wc["M0_model_refit_in_window"]["sigma"],
                     wc["ratio_to_M0_in_window"]))
    print("z S_FSR:", json.dumps(doc["resonances"]["z"]["s_fsr_authoritative"],
                                 ensure_ascii=False)[:800])
    print("closure:", json.dumps(doc["y4_closure"]["status"], ensure_ascii=False))


if __name__ == "__main__":
    main()