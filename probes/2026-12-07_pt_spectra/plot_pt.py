# -*- coding: utf-8 -*-
"""Figure and prediction verdicts of the pT probe (probe; display only).

Reads pt_<line>.npz / pt_<line>.json of pt_spectra.py for J/psi, psi(2S), Upsilon(1S), Z.  Judges the predictions
PP1 .. PP7 written in pt_spectra.py on 1 GeV bins (four of the stored 0.25 GeV bins), writes pt_summary.json and draws
the same pairs before and after the response: mass, single-muon pT, pair pT, with output / truth below the pT panels.
"Holds 1 percent": the truth histogram's bin holds at least 1 percent of the histogram's total (end bins included).
usage: python -B plot_pt.py  -> figures/2026-12-07_pt_spectra/truth_and_output_pt.png, pt_summary.json
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(ROOT, "figures", "2026-12-07_pt_spectra")
os.makedirs(OUT, exist_ok=True)
LINES = (("Jpsi", "J/ψ (used in the fit)"), ("psi2S", "ψ(2S) (held out)"), ("Y1S", "Υ(1S) (held out)"), ("Z", "Z (used in the fit)"))
ONIA = ("Jpsi", "psi2S", "Y1S")
WKEY = {"Jpsi": "Jpsi", "psi2S": "psi2S", "Y1S": "Ups", "Z": "Z"}
INK, MUTED, GRID, FILL, FEDGE = "#1f2328", "#6b7280", "#e5e7eb", "#b8e3d3", "#1baf7a"     # colours of the entities as in the figures of 2026-12-04
COL = {"F": "#2a78d6", "T": "#7b5bd6", "K": "#eb6834"}
NAME = {"F": "output: kernel + fields", "T": "output: kernel + twelve parameters", "K": "output: kernel alone"}
VAR = ("K", "T", "F")
LS = {"F": "-", "K": (0, (4, 2)), "T": (0, (1, 1.5))}
LW = {"F": 2.0, "T": 1.2, "K": 1.2}
LIM = {("mu", "Jpsi"): 0.15, ("mu", "psi2S"): 0.15, ("mu", "Y1S"): 0.15, ("mu", "Z"): 0.06,
       ("pair", "Jpsi"): 0.06, ("pair", "psi2S"): 0.06, ("pair", "Y1S"): 0.15, ("pair", "Z"): 0.08}     # half ranges of the ratio panels
K1 = 4            # 0.25 GeV -> 1 GeV


def inner(h, k=1):
    a = np.asarray(h)[..., 1:-1]
    return a.reshape(a.shape[:-1] + (-1, k)).sum(axis=-1)


def ratio(z, v, kind, block=None):
    g, o = z["%s_%s_gen" % (v, kind)], z["%s_%s_out" % (v, kind)]
    g, o = (g.sum(axis=0), o.sum(axis=0)) if block is None else (g[block], o[block])
    share = inner(g, K1) / g.sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(inner(g, K1) > 0, inner(o, K1) / inner(g, K1), np.nan)
    return r, share


def quant(h, lo, hi, qs):
    nb = h.size - 2
    c = np.cumsum(h) / h.sum()
    return np.interp(qs, c[:-1], lo + (hi - lo) * np.arange(nb + 1) / nb)


def worst(r, use):
    if not use.any():
        return {"bins": 0, "largest_deviation": None, "bin_from_GeV": None}
    d = np.where(use, np.abs(r - 1.0), -1.0)
    i = int(np.argmax(d))
    return {"bins": int(use.sum()), "largest_deviation": float(d[i]), "bin_from_GeV": float(i)}


def main():
    Z, J = {}, {}
    for line, _ in LINES:
        Z[line] = np.load(os.path.join(HERE, "pt_%s.npz" % line))
        J[line] = json.load(open(os.path.join(HERE, "pt_%s.json" % line), encoding="utf-8"))
    wst = json.load(open(os.path.join(ROOT, "probes", "2026-12-04_network_interpolation", "ni_truth_widths.json"), encoding="utf-8"))["widths_GeV"]
    lowedge = np.arange(200, dtype=float)
    S = {"label": "probe; pT of the templates' pairs before and after the response; display only; sandbox numbers", "lines": {}, "predictions": {}}
    counted = {}
    for line, _ in LINES:
        z, rd = Z[line], J[line]["readings"]
        rm, sm = ratio(z, "F", "mu")
        rp, sp = ratio(z, "F", "pair")
        use_mu = (sm >= 0.01) & (lowedge >= 15.0) if line in ONIA else (sm >= 0.01)
        use_pr = (sp >= 0.01) & (lowedge >= 24.0) if line in ONIA else (sp >= 0.01)
        counted[line] = use_mu
        nblk = z["F_mu_gen"].shape[0]
        blk = np.array([ratio(z, "F", "mu", b)[0] for b in range(nblk)])
        spread = float(np.nanmax(np.abs(blk[:, use_mu] - rm[use_mu]))) if nblk > 1 and use_mu.any() else None
        dv = {v: ratio(z, v, "mu")[0] for v in VAR}
        var_diff = float(max(np.nanmax(np.abs(dv[a][use_mu] - dv[b][use_mu])) for a, b in (("K", "T"), ("K", "F"), ("T", "F")))) if use_mu.any() else None
        q = rd["F"]["ln_pt_out_over_gen_single_muon_q16_q50_q84"]
        qp = rd["F"]["ln_pair_pt_out_over_gen_q16_q50_q84"]
        qm = rd["F"]["ln_mass_out_over_gen_q16_q50_q84"]
        S["lines"][line] = {
            "pairs_in_pool": J[line]["pairs"], "blocks": nblk, "known_answers": J[line]["known_answers"],
            "selected_weight": {v: rd[v]["selected_weight"] for v in VAR}, "effective_pairs": {v: rd[v]["effective_pairs"] for v in VAR},
            "single_muon_ln_pt_out_over_truth": {v: {"half_width_68": 0.5 * (rd[v]["ln_pt_out_over_gen_single_muon_q16_q50_q84"][2] - rd[v]["ln_pt_out_over_gen_single_muon_q16_q50_q84"][0]),
                                                     "median": rd[v]["ln_pt_out_over_gen_single_muon_q16_q50_q84"][1]} for v in VAR},
            "pair_ln_pt_out_over_truth": {v: {"half_width_68": 0.5 * (rd[v]["ln_pair_pt_out_over_gen_q16_q50_q84"][2] - rd[v]["ln_pair_pt_out_over_gen_q16_q50_q84"][0]),
                                              "median": rd[v]["ln_pair_pt_out_over_gen_q16_q50_q84"][1]} for v in VAR},
            "mass_ln_out_over_truth": {v: {"half_width_68": 0.5 * (rd[v]["ln_mass_out_over_gen_q16_q50_q84"][2] - rd[v]["ln_mass_out_over_gen_q16_q50_q84"][0]),
                                           "median": rd[v]["ln_mass_out_over_gen_q16_q50_q84"][1]} for v in VAR},
            "mass_out_half_width_68_GeV": {v: rd[v]["mass_out_half_width_68_GeV"] for v in VAR},
            "steps_share_in": {v: rd[v]["share_in_generated_pt_fail_the_steps"] for v in VAR},
            "steps_share_out": {v: rd[v]["share_out_generated_pass_output_fails"] for v in VAR},
            "single_muon_ratio_F_counted_bins": worst(rm, use_mu), "pair_ratio_F_counted_bins": worst(rp, use_pr),
            "single_muon_ratio_F_first_bins_from_the_lower_step": ({"bin_from_GeV": [8.0, 9.0, 13.0, 14.0], "output_over_truth": [float(rm[i]) for i in (8, 9, 13, 14)]} if line in ONIA else None),
            "largest_difference_between_a_block_and_all_in_counted_bins": spread, "largest_difference_between_two_variants_in_counted_bins": var_diff,
            "single_muon_response_by_gen_pt_and_eta_F": rd["F"]["single_muon_response_by_gen_pt_and_eta"],
        }
        S["lines"][line]["_q"] = [q, qp, qm]
    L = S["lines"]
    hw = {l: L[l]["single_muon_ln_pt_out_over_truth"]["F"]["half_width_68"] for l, _ in LINES}
    med = {l: L[l]["single_muon_ln_pt_out_over_truth"]["F"]["median"] for l, _ in LINES}
    rz, sz = ratio(Z["Z"], "F", "mu")
    edge = (lowedge >= 40.0) & (lowedge < 55.0)
    rzp, _ = ratio(Z["Z"], "F", "pair")
    P = S["predictions"]
    P["PP1"] = {"largest_deviation_by_line": {l: L[l]["single_muon_ratio_F_counted_bins"]["largest_deviation"] for l in ONIA},
                "hit": bool(all(L[l]["single_muon_ratio_F_counted_bins"]["largest_deviation"] <= 0.03 for l in ONIA))}
    P["PP2"] = {"largest_deviation_all_counted": L["Z"]["single_muon_ratio_F_counted_bins"]["largest_deviation"],
                "largest_deviation_between_40_and_55_GeV": float(np.nanmax(np.abs(rz[edge] - 1.0))),
                "hit": bool(L["Z"]["single_muon_ratio_F_counted_bins"]["largest_deviation"] <= 0.10 and np.nanmax(np.abs(rz[edge] - 1.0)) > 0.02)}
    P["PP3"] = {"half_width_68_by_line": hw, "hit": bool(all(0.012 <= h <= 0.030 for h in hw.values()))}
    P["PP4"] = {"median_by_line": med, "hit": bool(all(abs(m) < 2e-3 for m in med.values()))}
    P["PP5"] = {"onia_largest_deviation_by_line": {l: L[l]["pair_ratio_F_counted_bins"]["largest_deviation"] for l in ONIA},
                "Z_largest_deviation_below_10_GeV": float(np.nanmax(np.abs(rzp[:10] - 1.0))),
                "hit": bool(all((L[l]["pair_ratio_F_counted_bins"]["largest_deviation"] or 0.0) <= 0.03 for l in ONIA) and np.nanmax(np.abs(rzp[:10] - 1.0)) > 0.02)}
    P["PP6"] = {"Jpsi_share_in_F": L["Jpsi"]["steps_share_in"]["F"], "hit": bool(0.005 <= L["Jpsi"]["steps_share_in"]["F"] <= 0.04)}
    P["PP7"] = {"largest_difference_between_two_variants_by_line": {l: L[l]["largest_difference_between_two_variants_in_counted_bins"] for l, _ in LINES},
                "hit": bool(all(L[l]["largest_difference_between_two_variants_in_counted_bins"] < 0.01 for l, _ in LINES))}
    P["hits"] = int(sum(1 for k in ("PP1", "PP2", "PP3", "PP4", "PP5", "PP6", "PP7") if P[k]["hit"]))

    # ------------------------------------------------------------------ figure
    fig = plt.figure(figsize=(16.0, 12.6))
    outer = fig.add_gridspec(3, 4, height_ratios=[2.2, 3.5, 3.5], hspace=0.30, wspace=0.25, left=0.055, right=0.99, top=0.875, bottom=0.075)
    for c, (line, title) in enumerate(LINES):
        z, rd = Z[line], J[line]["readings"]["F"]
        q, qp, qm = S["lines"][line].pop("_q")
        unit, sc = ("GeV", 1.0) if line == "Z" else ("MeV", 1e3)
        # ---- mass
        ax = fig.add_subplot(outer[0, c])
        lo, hi, nb = z["mass_range"]
        k = 4
        ed = np.linspace(lo, hi, int(nb) // k + 1)
        wbin = ed[1] - ed[0]
        tot = z["F_mass_out"].sum()
        g, o = inner(z["F_mass_gen"].sum(axis=0), k) / tot / wbin, inner(z["F_mass_out"].sum(axis=0), k) / tot / wbin
        ax.stairs(g, ed, fill=True, color=FILL, ec=FEDGE, lw=0.9)
        ax.stairs(o, ed, color=COL["F"], lw=1.6)
        ax.set_yscale("log")
        ax.set_ylim(max(o.max(), g.max()) * 2e-4, max(o.max(), g.max()) * 400.0)
        ax.set_xlim(lo, hi)
        ax.set_title(title, fontsize=11.5, color=INK, pad=6)
        ax.set_xlabel("mass of the pair (GeV)", fontsize=9)
        if c == 0:
            ax.set_ylabel("share of pairs per GeV", fontsize=9)
        w = wst.get(WKEY[line], {})
        ax.text(0.03, 0.965, "half width of the central 68%%\ntruth %.2f %s, output %.*f %s\nln(m output / m truth): %.2f%%" % (
            sc * w.get("input_truth", float("nan")), unit, 2 if line == "Z" else 1, sc * rd["mass_out_half_width_68_GeV"], unit, 100 * 0.5 * (qm[2] - qm[0])),
            transform=ax.transAxes, va="top", fontsize=8.5, color=INK, bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.5))
        # ---- single-muon pT and pair pT
        for row, kind, kdisp, lab, qq in ((1, "mu", 2 if line in ONIA else 4, "pT of a muon (GeV)", q), (2, "pair", 4, "pT of the pair (GeV)", qp)):
            sub = outer[row, c].subgridspec(2, 1, height_ratios=[2.5, 1.0], hspace=0.07)
            a1 = fig.add_subplot(sub[0])
            a2 = fig.add_subplot(sub[1], sharex=a1)
            hg, ho = z["F_%s_gen" % kind].sum(axis=0), z["F_%s_out" % kind].sum(axis=0)
            x0, x1 = quant(hg, 0.0, 200.0, [0.0005, 0.995])
            x0, x1 = max(0.0, 5.0 * np.floor(x0 / 5.0)), 5.0 * np.ceil(x1 / 5.0)
            ed = np.linspace(0.0, 200.0, 800 // kdisp + 1)
            wbin = ed[1] - ed[0]
            g, o = inner(hg, kdisp) / hg.sum() / wbin, inner(ho, kdisp) / ho.sum() / wbin
            a1.stairs(g, ed, fill=True, color=FILL, ec=FEDGE, lw=0.9)
            a1.stairs(o, ed, color=COL["F"], lw=1.6)
            a1.set_yscale("log")
            vis = (ed[:-1] >= x0) & (ed[1:] <= x1) & (g > 0)
            a1.set_ylim(g[vis].min() * 0.5, g[vis].max() * (40.0 if line == "Z" else 6.0))      # room for the three lines of text above the Z's broad peak
            a1.set_xlim(x0, x1)
            plt.setp(a1.get_xticklabels(), visible=False)
            if c == 0:
                a1.set_ylabel("share per GeV", fontsize=9)
                a2.set_ylabel("output / truth", fontsize=9)
            what = "ln(pT output / pT truth), per muon" if kind == "mu" else "ln(pT output / pT truth), pair"
            a1.text(0.97, 0.95, "%s\nhalf width of the central 68%%: %.2f%%\nmedian: %+.2f%%" % (what, 100 * 0.5 * (qq[2] - qq[0]), 100 * qq[1]),
                    transform=a1.transAxes, va="top", ha="right", fontsize=8.5, color=INK)
            e1 = np.arange(201, dtype=float)
            a2.axhline(1.0, color=MUTED, lw=0.8)
            for v in ("F", "T", "K"):
                r, share = ratio(z, v, kind)
                r = np.where(share >= 0.002, r, np.nan)
                a2.stairs(r, e1, color=COL[v], lw=LW[v], ls=LS[v], baseline=None)
            lim = LIM[(kind, line)]
            a2.set_ylim(1.0 - lim, 1.0 + lim)
            a2.set_xlabel(lab, fontsize=9)
            if line in ONIA and kind == "mu":
                for s in z["steps"]:
                    a1.axvline(float(s), color=INK, lw=0.9, ls=(0, (2, 2)))
                    a2.axvline(float(s), color=INK, lw=0.9, ls=(0, (2, 2)))
            for a in (a1, a2):
                a.grid(color=GRID, lw=0.6)
                a.set_axisbelow(True)
                a.spines[["top", "right"]].set_visible(False)
                a.tick_params(labelsize=8.5)
        ax.grid(color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8.5)
    handles = [Patch(fc=FILL, ec=FEDGE, label="truth: the generated pairs (after radiation, before the detector)"),
               Line2D([], [], color=COL["F"], lw=2, label=NAME["F"]),
               Line2D([], [], color=INK, lw=0.9, ls=(0, (2, 2)), label="trigger steps, applied to the output pT: softer muon 8 GeV, harder muon 13 GeV"),
               Line2D([], [], color=COL["T"], lw=1.4, ls=LS["T"], label=NAME["T"] + " (ratio panels only)"),
               Line2D([], [], color=COL["K"], lw=1.4, ls=LS["K"], label=NAME["K"] + " (ratio panels only)")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.962), ncol=3, frameon=False, fontsize=9.5)
    fig.suptitle("The same simulated pairs before and after the detector response: the mass changes completely, the pT spectra hardly "
                 "(probe; one check; sandbox numbers)", fontsize=12.5, color=INK, y=0.988)
    fig.text(0.055, 0.008, "Truth and output are the same pairs with the same weights. Pairs are selected on the output: a cell of the fit, mass inside the window shown, "
             "and for the quarkonia the two trigger steps.\nRatio panels: 1 GeV bins that hold at least 0.2% of the weight. "
             "Υ(1S): a gun sample carrying the pair-pT weights of the interpolation (5 GeV bins of the output pT), which gives the steps in its pair-pT panel.\n"
             "Mass half widths: truth as stored on 2026-12-04; output for the sample's own mix of cells "
             "(the figure of 2026-12-04 weights each cell by the data's yield, which gives 98.4 MeV for the Υ(1S) instead of 103.5).",
             fontsize=8.5, color=MUTED, va="bottom")
    path = os.path.join(OUT, "truth_and_output_pt.png")
    fig.savefig(path, dpi=150)
    json.dump(S, open(os.path.join(HERE, "pt_summary.json"), "w", encoding="utf-8"), indent=1)
    print(path)
    print(json.dumps(S["predictions"], indent=1))


if __name__ == "__main__":
    main()
