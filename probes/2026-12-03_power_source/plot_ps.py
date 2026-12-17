# -*- coding: utf-8 -*-
"""Figure of the power question (probe; sandbox numbers).  Second version: the first one (panel b's row labels drawn
over panel a) is replaced.
usage: python -B plot_ps.py -> figures/2026-12-03_power_source/power_source.png
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(ROOT, "figures", "2026-12-03_power_source")
os.makedirs(OUT, exist_ok=True)
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, GREY, BAND = "#2a78d6", "#eb6834", "#8a8984", "#efeeea"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                     "axes.titlesize": 9.6, "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF})
J = lambda f: json.load(open(os.path.join(HERE, f), encoding="utf-8"))
SUSPECT = ["0.6-1.2 x 1.8-2.4, opposite sides", "0-0.6 x 1.8-2.4, opposite sides"]


def tidy(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def panel_lever(ax):
    pt = np.geomspace(8.0, 1000.0, 300)
    x = pt / 45.0
    ax.axvspan(13.0, 60.0, color=BAND, lw=0, zorder=0)
    ax.text(28.0, 1.90, "muon pT of the\nZ rows (13 to 60 GeV)", fontsize=7.8, color=INK2, ha="center", va="top")
    ax.plot(pt, x ** 0.17, color=BLUE, lw=2.0, label="power family, p = 1.17")
    g = -0.033
    ax.plot(pt, (x + g) / ((1.0 + g) * x), color=ORANGE, lw=2.0, label="affine family, g = -0.033")
    ax.axhline(1.0, color=INK, lw=0.9, ls=(0, (4, 3)))
    for m, lab in ((404.0, "Z'(1 TeV)"), (787.0, "Z'(2 TeV)")):
        v = (m / 45.0) ** 0.17
        ax.plot([m], [v], "o", ms=6.5, color=BLUE, mec=SURF, mew=1.2, zorder=4)
        ax.annotate("%s\nx %.2f" % (lab, v), (m, v), xytext=(-6, 9), textcoords="offset points", fontsize=8.0, ha="right", va="bottom", color=INK)
    ax.set_xscale("log")
    ax.set_xlim(8, 1000)
    ax.set_ylim(0.6, 1.95)
    ax.set_xticks([10, 20, 45, 100, 200, 400, 800])
    ax.set_xticklabels(["10", "20", "45", "100", "200", "400", "800"])
    ax.minorticks_off()
    ax.set_xlabel("muon pT  [GeV]")
    ax.set_ylabel("charge-odd part / linear law")
    ax.set_title("a  Two families that agree in the rows and part at the Z'", loc="left", color=INK)
    ax.legend(loc="lower right", frameon=False, fontsize=8.0)
    tidy(ax)


def panel_readings(ax):
    d, w2 = J("ps_data_run.json"), J("ps_world2.json")
    rows = [("data, model without background", {k: (d["power"]["plain"][k]["at"], d["power"]["plain"][k]["sigma"]) for k in ("Z_only", "joint")}),
            ("data, model with background", {k: (d["power"]["k1.5"][k]["at"], d["power"]["k1.5"][k]["sigma"]) for k in ("Z_only", "joint")}),
            ("closed world, truth 1\n(the simulated map)", {k: (w2["summary"]["power"][k]["mean"], w2["summary"]["power"][k]["se"]) for k in ("Z_only", "joint")})]
    if os.path.exists(os.path.join(HERE, "ps_leave.json")):
        S = J("ps_leave.json")["summary"]
        g = lambda kind, n: {k: (S[k][kind][n]["at"], S[k][kind][n]["sigma"]) if kind == "data" else (S[k][kind][n]["mean"], S[k][kind][n]["se"]) for k in ("Z_only", "joint")}
        rows += [("closed world, truth 1\n(the data's own fields)", g("world", "all")),
                 ("data without the rows in question\n(491 rows)", g("data", "no_13o_03o")),
                 ("closed world without those rows,\ntruth 1", g("world", "no_13o_03o")),
                 ("data without the control rows\n(393 rows, the same pT)", g("data", "no_12o_22o"))]
    ys = np.arange(len(rows))[::-1].astype(float)
    ax.axvline(1.0, color=INK, lw=0.9, ls=(0, (4, 3)), zorder=1)
    for y, (lab, v) in zip(ys, rows):
        world = "closed world" in lab
        for dy, key, col in ((0.14, "Z_only", BLUE), (-0.14, "joint", ORANGE)):
            a, e = v[key]
            ax.errorbar([a], [y + dy], xerr=[e or 0.0], fmt="o" if not world else "D", ms=5.4 if not world else 4.8, color=col, mfc=col if not world else SURF, mec=col, mew=1.2,
                        lw=1.2, capsize=0, zorder=3)
            ax.text(1.46, y + dy, "%.3f" % a, fontsize=7.6, color=INK2, va="center", ha="right")
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows], fontsize=8.0)
    ax.set_xlim(0.72, 1.47)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlabel("profiled power p")
    ax.errorbar([], [], xerr=[], fmt="o", ms=5.4, color=BLUE, label="Z rows only")
    ax.errorbar([], [], xerr=[], fmt="o", ms=5.4, color=ORANGE, label="Z and J/psi rows")
    ax.plot([], [], "D", ms=4.8, color=INK2, mfc=SURF, mec=INK2, mew=1.2, ls="none", label="closed world (what a truth of 1 reads)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), frameon=False, fontsize=7.8, ncol=3, columnspacing=1.0, handletextpad=0.3)
    ax.set_title("b  What the profile reads", loc="left", color=INK)
    tidy(ax, "x")


def panel_share(ax):
    R = [r for r in J("ps_rows.json")["configurations"] if "share_from_peak" in r]
    lo, hi = 0.002, 0.7
    ax.plot([lo, hi], [lo, hi], color=INK, lw=0.9, ls=(0, (4, 3)), zorder=1)
    for r in R:
        sus = r["name"] in SUSPECT
        ax.errorbar([r["share_same_sign"]], [max(r["share_from_peak"], lo)], yerr=[r["share_from_peak_err"]], fmt="o", ms=6.2 if sus else 5.0, color=ORANGE if sus else GREY,
                    mec=SURF, mew=0.9, lw=1.0, capsize=0, zorder=4 if sus else 3)
    for r in R:
        if r["name"] in SUSPECT:
            ax.annotate(r["name"].replace(", opposite sides", "\nopposite sides"), (r["share_same_sign"], r["share_from_peak"]), xytext=(-8, 10), textcoords="offset points",
                        fontsize=7.6, ha="right", va="bottom", color=INK)
    ax.plot([], [], "o", ms=6.2, color=ORANGE, mec=SURF, label="the two configurations in question")
    ax.plot([], [], "o", ms=5.0, color=GREY, mec=SURF, label="the other eighteen")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("background share, 1.5 x same-sign / opposite-sign")
    ax.set_ylabel("background share from the shape of the mass spectrum")
    ax.legend(loc="lower right", frameon=False, fontsize=7.8)
    ax.set_title("c  The background in the rows is what was assumed", loc="left", color=INK)
    tidy(ax, "both")


def panel_amplitude(ax, W):
    rows = {r["name"]: r for r in J("ps_rows.json")["configurations"] if "pt_outer_data" in r}
    pt = np.linspace(11.0, 50.0, 100)
    ax.axhline(1.0, color=INK, lw=0.9, ls=(0, (4, 3)), zorder=1)
    ax.plot(pt, (pt / 45.0) ** 0.2, color=GREY, lw=1.4, zorder=1)
    ax.text(12.0, (12.0 / 45.0) ** 0.2 - 0.035, "what p = 1.2 would give", fontsize=7.6, color=INK2, va="top", rotation=17)
    cat = lambda n: 0 if ("1.8-2.4" in n.split(",")[0].split(" x ")[1] and "opposite" in n and "1.8-2.4" not in n.split(" x ")[0]) else (1 if "1.8-2.4" in n else 2)
    style = {0: (ORANGE, "one muon at |eta| 1.8-2.4, partner at |eta| < 1.8 on the opposite side"), 1: (BLUE, "a muon at |eta| 1.8-2.4, other pairings"),
             2: (GREY, "no muon beyond |eta| 1.8")}
    left_out = []
    for t in W["table"]["configuration"]:
        if not t or t["name"] not in rows:
            continue
        a = t["a"]
        y, e = a["data"] / a["replica_mean"], a["scatter"] / a["replica_mean"]
        r = rows[t["name"]]
        x = 0.5 * (r["pt_outer_data"] + r["pt_inner_data"])
        if e > 0.45:
            left_out.append("%s: %.2f +- %.2f" % (t["name"], y, e))
            continue
        c = cat(t["name"])
        ax.errorbar([x], [y], yerr=[e], fmt="o", ms=6.0, color=style[c][0], mfc=style[c][0] if "opposite" in t["name"] else SURF, mec=style[c][0], mew=1.3, lw=1.1, capsize=0,
                    zorder=4 if c == 0 else 3)
        if t["name"] in SUSPECT or t["name"] == "1.2-1.8 x 1.2-1.8, opposite sides":
            ax.annotate(t["name"].replace(", opposite sides", ""), (x, y), xytext=(7, -3 if t["name"] in SUSPECT else 6), textcoords="offset points", fontsize=7.6, color=INK,
                        va="center", ha="left")
    for c in (0, 1, 2):
        ax.plot([], [], "o", ms=6.0, color=style[c][0], label=style[c][1])
    ax.plot([], [], "o", ms=6.0, color=INK2, mfc=SURF, mec=INK2, mew=1.3, label="open: both muons on the same side")
    ax.set_xlim(11.0, 50.0)
    ax.set_ylim(0.2, 1.62)
    ax.set_xlabel("mean muon pT of the configuration  [GeV]")
    ax.set_ylabel("charge-odd part found / predicted by the linear law")
    ax.legend(loc="lower right", frameon=False, fontsize=7.4, handletextpad=0.3)
    ax.set_title("d  Where the charge-odd part falls short (bars: scatter of 48 closed-world replicas)", loc="left", color=INK)
    tidy(ax)
    return left_out


def panel_split(ax, W):
    T = [t for t in W["table"]["configuration"] if t and "a_out" in t and t["a_out"]["scatter"] / abs(t["a_out"]["replica_mean"]) < 0.6]
    ys = np.arange(len(T))[::-1].astype(float)
    ax.axvline(1.0, color=INK, lw=0.9, ls=(0, (4, 3)), zorder=1)
    for y, t in zip(ys, T):
        for dy, key, col in ((0.15, "a_out", BLUE), (-0.15, "a_in", ORANGE)):
            b = t[key]
            if b["scatter"] / abs(b["replica_mean"]) > 1.5:
                continue
            ax.errorbar([b["data"] / b["replica_mean"]], [y + dy], xerr=[b["scatter"] / abs(b["replica_mean"])], fmt="o", ms=5.4, color=col, mec=SURF, mew=0.9, lw=1.2, capsize=0, zorder=3)
    ax.set_yticks(ys)
    ax.set_yticklabels([t["name"].replace(" sides", "") for t in T], fontsize=7.8)
    ax.set_xlim(0.0, 2.45)
    ax.set_ylim(-0.6, len(T) - 0.4)
    ax.errorbar([], [], xerr=[], fmt="o", ms=5.4, color=BLUE, label="made by the field at |eta| >= 1.8")
    ax.errorbar([], [], xerr=[], fmt="o", ms=5.4, color=ORANGE, label="made by the field at |eta| < 1.8")
    ax.legend(loc="upper right", frameon=False, fontsize=7.6, handletextpad=0.3, borderaxespad=0.2)
    ax.set_xlabel("found / predicted by the linear law")
    ax.set_title("e  The charge-odd part split by where its field sits", loc="left", color=INK)
    tidy(ax, "x")


def panel_elsewhere(ax, W):
    L = W["look_elsewhere"]
    v = np.array(L["replica_max_abs_z"])
    bins = np.arange(0.0, max(v.max(), L["data_max_abs_z"]) + 0.5, 0.25)
    ax.hist(v, bins=bins, color=GREY, edgecolor=SURF, lw=1.0, zorder=2)
    ax.axvline(L["data_max_abs_z"], color=ORANGE, lw=2.0, zorder=3)
    top = ax.get_ylim()[1] * 1.6
    ax.set_ylim(0, top)
    ax.text(L["data_max_abs_z"] - 0.08, top * 0.58, "the data:\n%.2f" % L["data_max_abs_z"], fontsize=8.2, color=INK, ha="right", va="top")
    ax.text(0.03, 0.97, "%d of %d replicas reaches it. The two beyond 4 sit\nin the two sparsest configurations (scatter 0.28\nand 0.31), not in the one in question."
            % (L["replicas_with_max_at_least_the_data"], len(v)), transform=ax.transAxes, fontsize=7.6, color=INK2, va="top")
    ax.set_xlabel("farthest of the %d configurations from the linear law  [scatters]" % len(L["configurations"]))
    ax.set_ylabel("closed-world replicas")
    ax.set_title("f  Is the farthest configuration a fluctuation", loc="left", color=INK)
    tidy(ax)


def main():
    have3 = os.path.exists(os.path.join(HERE, "ps_where3.json"))
    W = J("ps_where3.json") if have3 else None
    fig = plt.figure(figsize=(18.2, 10.6))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.0, 1.22, 1.0], hspace=0.46, wspace=0.42)
    panel_lever(fig.add_subplot(gs[0, 0]))
    panel_readings(fig.add_subplot(gs[0, 1]))
    panel_share(fig.add_subplot(gs[0, 2]))
    left_out = []
    if have3:
        left_out = panel_amplitude(fig.add_subplot(gs[1, 0:2]), W)
        gs2 = gs[1, 2].subgridspec(2, 1, hspace=0.62, height_ratios=[1.35, 1.0])
        panel_split(fig.add_subplot(gs2[0]), W)
        panel_elsewhere(fig.add_subplot(gs2[1]), W)
    fig.suptitle("Where the data's wish for a power above 1 comes from: the charge-odd part of the Z rows against the linear law.  Probe; sandbox numbers, data readings are not results.",
                 x=0.012, ha="left", fontsize=10.4, color=INK, y=0.992)
    fig.subplots_adjust(left=0.05, right=0.99, top=0.94, bottom=0.085)
    fig.savefig(os.path.join(OUT, "power_source.png"), dpi=150)
    print("wrote power_source.png ; not drawn in panel d (scatter above 0.45):", left_out)


if __name__ == "__main__":
    main()
