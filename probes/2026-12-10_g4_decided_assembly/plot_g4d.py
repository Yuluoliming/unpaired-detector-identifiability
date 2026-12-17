# -*- coding: utf-8 -*-
"""Figure of g4d.json: the 32 tests of the held-out comparison with the error assembled as decided on 2026-12-10,
and the combinations shown beside.  PROBE; not a judgment (the readings were seen before the choices were made)."""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
FIG = os.path.join(ROOT, "figures", "2026-12-10_g4_decided_assembly")
R = json.load(open(os.path.join(HERE, "g4d.json"), encoding="utf-8"))
LINE = R["line"]
BLUE, GREY, RED, INK, MUTED = "#0072B2", "#8C8C8C", "#B2182B", "#222222", "#666666"
XMAX = 4.6
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False, "axes.edgecolor": "#555555",
                     "axes.labelcolor": INK, "xtick.color": "#555555", "ytick.color": INK})

NAME = {"psi2S": "psi(2S)", "Ups": "Upsilon"}
rows = []                                                   # (label, {quantity: test}, kind)
for conf in ("psi2S", "Ups"):
    cells = {}
    for t in R["tests"]:
        if t["configuration"].startswith(conf):
            cells.setdefault(t["label"], {})[t["quantity"]] = t
    for lab, d in cells.items():
        rows.append(("%s  %s" % (NAME[conf], "combined (judged cells)" if lab.startswith("combined") else lab), d, "combined" if lab.startswith("combined") else "cell"))
    rows.append((None, None, "gap"))
beside = {}
for t in R["beside"]:
    beside.setdefault((t["configuration"].split("|")[0], t["label"], "SS all" in t["configuration"]), {})[t["quantity"]] = t
for (conf, lab, ssall), d in beside.items():
    rows.append(("%s  %s" % (NAME[conf], lab.replace("combined, ", "combined: ").replace(" (2, 3, 7, 8)", "")), d, "beside"))

fig, axes = plt.subplots(1, 2, figsize=(13.6, 9.6), sharey=True)
ys, labels, y = [], [], 0
for lab, d, kind in rows:
    if kind == "gap":
        y += 0.6
        continue
    ys.append((y, lab, d, kind))
    y += 1
for ax, q, title in zip(axes, ("delta", "s"), ("(a) peak position: (delta - expectation) / error", "(b) width: (s - 1) / error")):
    ax.axvspan(-LINE, LINE, color="#F3F3F3", lw=0)
    for x in (-LINE, LINE):
        ax.axvline(x, color=RED, lw=1.1, ls="--")
    ax.axvline(0.0, color="#BBBBBB", lw=0.9)
    for yy, lab, d, kind in ys:
        t = d[q]
        col = BLUE if kind != "beside" else MUTED
        for val, face, edge, size in ((t["pull_stat_only"], "white", GREY, 6.5), (t["pull"], col, "white", 8.0 if kind == "combined" else 6.5)):
            x = max(-XMAX, min(XMAX, val))
            ax.plot([x], [yy], marker="o" if abs(val) <= XMAX else (">" if val > 0 else "<"), ms=size, mfc=face, mec=edge, mew=1.2, ls="none", zorder=3)
        ax.plot([max(-XMAX, min(XMAX, t["pull_stat_only"])), max(-XMAX, min(XMAX, t["pull"]))], [yy, yy], color="#CCCCCC", lw=1.0, zorder=1)
        off = [("%.1f" % t["pull"]) if abs(t["pull"]) > XMAX else None, ("stat. only %.1f" % t["pull_stat_only"]) if abs(t["pull_stat_only"]) > XMAX else None]
        if any(off):
            side = 1 if max(t["pull"], t["pull_stat_only"]) > 0 else -1
            ax.annotate(", ".join(o for o in off if o), (side * XMAX, yy), textcoords="offset points", xytext=(-8 * side, 7), ha="right" if side > 0 else "left", fontsize=8, color=INK)
        if kind == "combined":
            ax.annotate("%+.2f" % t["pull"], (max(-XMAX, min(XMAX, t["pull"])), yy), textcoords="offset points", xytext=(0, -13), ha="center", fontsize=8.5, color=INK)
    ax.set_xlim(-XMAX - 0.2, XMAX + 0.2)
    ax.set_xlabel("pull")
    ax.set_title(title, fontsize=10.5, loc="left")
    ax.grid(axis="x", color="#E6E6E6", lw=0.6)
    ax.tick_params(axis="y", length=0)
axes[0].set_yticks([yy for yy, *_ in ys])
axes[0].set_yticklabels([lab for _, lab, _, _ in ys], fontsize=9)
axes[0].invert_yaxis()
first_beside = min(yy for yy, _, _, kind in ys if kind == "beside")
for ax in axes:
    ax.axhline(first_beside - 0.8, color="#999999", lw=0.8)
axes[0].text(-XMAX, first_beside - 0.95, "shown beside, not judged", fontsize=8.5, color=MUTED, va="bottom")
h = [plt.Line2D([], [], marker="o", ls="none", mfc="white", mec=GREY, mew=1.2, ms=6.5, label="statistical error only"),
     plt.Line2D([], [], marker="o", ls="none", mfc=BLUE, mec="white", mew=1.2, ms=7.5, label="error assembled as decided on 2026-12-10: stat + posterior of the fields + rows of section 9"),
     plt.Line2D([], [], marker="o", ls="none", mfc=MUTED, mec="white", mew=1.2, ms=6.5, label="the same assembly, for the entries shown beside")]
h.append(plt.Line2D([], [], color=RED, lw=1.1, ls="--", label="line %.3f (32 tests jointly at 99.7 %%)" % LINE))
fig.legend(handles=h, loc="lower center", ncol=2, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.0))
S = R["summary"]["assemblies"]["ALL"]
fig.suptitle("Held-out resonances on readings already seen (probe; NOT a judgment: sections 7 to 9 are not frozen).  Largest of the 32 tests: %s %s, %.2f"
             % (NAME[S["largest"][0]], "combined delta" if S["largest"][2] == "delta" else "combined s", S["largest"][3]), fontsize=11, x=0.01, ha="left")
fig.tight_layout(rect=(0, 0.055, 1, 0.965))
os.makedirs(FIG, exist_ok=True)
fig.savefig(os.path.join(FIG, "g4_decided_assembly.png"), dpi=130)
print("figure written:", os.path.join(FIG, "g4_decided_assembly.png"))
