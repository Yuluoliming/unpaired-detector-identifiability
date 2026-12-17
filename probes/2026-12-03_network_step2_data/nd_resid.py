# -*- coding: utf-8 -*-
"""Where the group rows of step two do not close on data: residuals per group at the saved solutions (probe; GPU).

Label: probe, sandbox; my check (Fable).  Numbers not to be quoted.  A diagnostic: nothing here goes back into the fit.

For each window (frozen, 1.5, 2, 2.5 sigma68) the saved field vector of that run (nd_step2_fields.npz) is put back
into the block, and for every used group row the script keeps
    the group's (eta+ bin, eta- bin, delta-phi bin), its signal pairs, its background share in the frozen window,
    the mean pT of its harder and softer muon (model pairs, window weights),
    data minus model for the window mean (GeV) and for the window variance (ratio), each with its row error.
It then prints where the chi2 sits: by resonance, by the softer muon's pT, by |delta-phi|.
Known answer (written before the run): the chi2 of the group rows recomputed here equals nd_data_run.json's for every
window, to 1e-6 relative.
usage: python -B nd_resid.py -> nd_resid.json
"""
import json
import os
import sys

import numpy as np
import torch

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("ND_STAGE", "none")
import nd_step2 as ND  # noqa: E402

F64, DEV, T64 = ND.F64, ND.DEV, ND.T64
NE, NP = ND.NE, ND.NP


def group_pt(B, x):
    ch = B.ch
    acc = torch.zeros((3, B.G), dtype=F64, device=DEV)
    with torch.no_grad():
        for sl in B.chunks():
            m = ch.mass(B.vals(x, sl), sl)
            ok = B.gid[sl] >= 0
            gi = B.gid[sl][ok]
            wg = ch.w[sl][ok] * B.soft_g(m[ok], gi)
            pp, pn = 1.0 / ch.ipt_p[sl][ok], 1.0 / ch.ipt_n[sl][ok]
            for a, v in enumerate((wg, wg * torch.maximum(pp, pn), wg * torch.minimum(pp, pn))):
                acc[a].index_add_(0, gi, v)
    return (acc[1] / torch.clamp(acc[0], min=1e-300)).cpu().numpy(), (acc[2] / torch.clamp(acc[0], min=1e-300)).cpu().numpy()


def main():
    run = json.load(open(os.path.join(HERE, "nd_data_run.json"), encoding="utf-8"))["runs"]
    fields = np.load(os.path.join(HERE, "nd_step2_fields.npz"))
    out = {"label": "probe, sandbox; diagnostic", "known_answer": {}}
    worst = 0.0
    for bi, res in enumerate(("Z", "J")):
        B = ND.BlockD(res)
        out[res] = {}
        for wi, tag in enumerate(ND.WNAME):
            if tag not in run:
                continue
            d = B.data(wi)
            x = T64(fields[tag.replace(".", "p")])
            st = B.stats(x)
            c = B.chi2(st, d)
            ref = run[tag]["chi2"][bi]
            worst = max(worst, max(abs(c[k] - ref[k]) / max(abs(ref[k]), 1e-300) for k in range(3)))
            ok = d["ok"]
            n = lambda t: t.cpu().numpy()
            err_mu = np.where(ok, 1.0 / np.sqrt(np.maximum(n(d["w_mu"]), 1e-300)), np.nan)
            err_v = np.where(ok, 1.0 / np.sqrt(np.maximum(n(d["w_v"]), 1e-300)), np.nan)
            dmu = n(d["y_mu"]) - n(st["mu"])
            dv = n(d["y_v"]) - n(st["v"])
            hard, soft = group_pt(B, x)
            key = B.gkey
            iep, ien, dph = key // (NE * NP), (key // NP) % NE, key % NP
            adph = np.minimum(dph, NP - dph)
            g = {"eta_plus_bin": iep[ok].tolist(), "eta_minus_bin": ien[ok].tolist(), "dphi_bin": dph[ok].tolist(), "signal_pairs": d["S0"][ok].tolist(),
                 "background_share_frozen": B.fg[ok].tolist(), "pt_hard": hard[ok].tolist(), "pt_soft": soft[ok].tolist(),
                 "mean_data_minus_model_GeV": dmu[ok].tolist(), "mean_row_error_GeV": err_mu[ok].tolist(),
                 "variance_data_over_model": (n(d["y_v"])[ok] / n(st["v"])[ok]).tolist(), "variance_row_error_relative": (err_v[ok] / n(st["v"])[ok]).tolist()}
            pm, pv = dmu[ok] / err_mu[ok], dv[ok] / err_v[ok]
            wgt = 1.0 / err_mu[ok] ** 2
            summ = {"groups": int(ok.sum()), "chi2_mean": float(np.sum(pm ** 2)), "chi2_variance": float(np.sum(pv ** 2)),
                    "mean_residual_weighted_average_GeV": float(np.sum(wgt * dmu[ok]) / np.sum(wgt)), "mean_residual_rms_GeV": float(np.sqrt(np.mean(dmu[ok] ** 2))),
                    "mean_row_error_rms_GeV": float(np.sqrt(np.mean(err_mu[ok] ** 2))), "mean_pull_average": float(pm.mean()), "variance_pull_average": float(pv.mean()),
                    "variance_ratio_median": float(np.median(g["variance_data_over_model"])),
                    "corr_mean_pull_with_pt_soft": float(np.corrcoef(pm, soft[ok])[0, 1]), "corr_variance_pull_with_pt_soft": float(np.corrcoef(pv, soft[ok])[0, 1])}
            cls = {}
            q = np.quantile(soft[ok], [1.0 / 3.0, 2.0 / 3.0])
            for name, sel in (("pt_soft_low_third", soft[ok] < q[0]), ("pt_soft_mid_third", (soft[ok] >= q[0]) & (soft[ok] < q[1])), ("pt_soft_high_third", soft[ok] >= q[1]),
                              ("adphi_0", adph[ok] == 0), ("adphi_1", adph[ok] == 1), ("adphi_ge2", adph[ok] >= 2),
                              ("both_abs_eta_below_1.2", (np.abs(iep[ok] - 3.5) < 2) & (np.abs(ien[ok] - 3.5) < 2)),
                              ("any_abs_eta_above_1.2", (np.abs(iep[ok] - 3.5) > 2) | (np.abs(ien[ok] - 3.5) > 2))):
                if sel.sum():
                    cls[name] = {"groups": int(sel.sum()), "pt_soft_mean": float(soft[ok][sel].mean()), "chi2_mean_per_row": float(np.mean(pm[sel] ** 2)),
                                 "chi2_variance_per_row": float(np.mean(pv[sel] ** 2)), "mean_pull_average": float(pm[sel].mean()), "variance_pull_average": float(pv[sel].mean()),
                                 "mean_residual_average_MeV": float(1e3 * np.average(dmu[ok][sel], weights=wgt[sel])),
                                 "variance_ratio_average": float(np.mean(np.array(g["variance_data_over_model"])[sel]))}
            out[res][tag] = {"summary": summ, "classes": cls, "groups": g}
            print("%s %-6s: %3d group rows ; chi2 mean %.1f, variance %.1f ; mean: data - model weighted average %+.3f MeV, rms %.3f MeV against a row error of %.3f MeV ; "
                  "variance data/model median %.3f ; corr of the pulls with the softer muon's pT: mean %+.2f, variance %+.2f"
                  % (res, tag, summ["groups"], summ["chi2_mean"], summ["chi2_variance"], 1e3 * summ["mean_residual_weighted_average_GeV"], 1e3 * summ["mean_residual_rms_GeV"],
                     1e3 * summ["mean_row_error_rms_GeV"], summ["variance_ratio_median"], summ["corr_mean_pull_with_pt_soft"], summ["corr_variance_pull_with_pt_soft"]), flush=True)
            for name, v in cls.items():
                print("      %-24s %3d rows, soft pT %5.1f GeV: chi2/row mean %6.1f, variance %6.1f ; mean pull %+5.1f (%+.2f MeV) ; variance pull %+5.1f (data/model %.3f)"
                      % (name, v["groups"], v["pt_soft_mean"], v["chi2_mean_per_row"], v["chi2_variance_per_row"], v["mean_pull_average"], v["mean_residual_average_MeV"],
                         v["variance_pull_average"], v["variance_ratio_average"]), flush=True)
        del B
        torch.cuda.empty_cache()
    out["known_answer"] = {"largest_relative_difference_of_chi2": worst, "pass": bool(worst < 1e-6)}
    print("known answer: chi2 recomputed against nd_data_run.json, largest relative difference %.1e -> %s" % (worst, worst < 1e-6))
    json.dump(out, open(os.path.join(HERE, "nd_resid.json"), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
