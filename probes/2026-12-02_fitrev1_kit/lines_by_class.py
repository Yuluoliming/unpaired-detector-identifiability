"""For each class of array in the FITREV comparison: the three measured numbers a line can be set from.

  correct     the largest difference from the reference among three correct implementations
              (literal.py, FITREV1 by DeepSeek, FITREV2 by Sonnet)
  early stop  the tol = 1e-2 solutions handed in as the tol = 1e-4 ones (compare_grey_zone_control.json)
  planted     variance with n in place of n - 1 (compare_negative_control.json)

It also measures the Jacobian difference in the residual's own units: e_J = max_ij |dJ_ij| * h_j.  Since
J_ij = (r_i(x + h_j) - r_i(x - h_j)) / (2 h_j), a rounding difference of size eps in r gives |dJ_ij| * h_j <= eps,
whatever the step.  The line used so far (in units of each column's largest element) does not have this property.

Written before the run:
  L1  e_J of the three correct implementations is within a factor 3 of their own residual difference.
  L2  e_J separates correct from planted by more than 100; the column-max unit separates them by less than 20.
Output: lines_by_class.json, figures/2026-12-02_fitrev1_kit/lines_by_class.png.  Label: probe, my check.
"""
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import literal  # noqa: E402

CLASSES = [("r_x0", "residuals at the start"), ("r_xt", "residuals at the test point"),
           ("J_x0", "Jacobian (of column max)"), ("x", "solutions (sigma)"), ("r2", "pass-2 residuals"),
           ("chi2", "chi2"), ("sigma", "errors (rel)"), ("theta", "covariance (of sigma_i sigma_j)"),
           ("sd", "frozen denominators (rel)")]


def cls(k):
    if k in ("r_x0", "r_xt", "J_x0"):
        return k
    s = k.split("_")[-1]
    return "x" if s in ("x1", "x2") else s


def by_class(path):
    d = json.load(open(path))["arrays"]
    out = {}
    for k, v in d.items():
        if "largest" in v:
            out[cls(k)] = max(out.get(cls(k), 0.0), float(v["largest"]))
    return out


def early_stop():
    """Stopping at tolerance 1e-2 against 1e-4: the reference's own two sets of answers, in compare.py's units.
    (compare_grey_zone_control.json swaps only the solution arrays, so it cannot give the other classes.)"""
    ref = np.load(os.path.join(HERE, "reference.npz"))
    out = {}
    for cfg in ("P2", "P1"):
        a, t = cfg + "_adopted_", cfg + "_tight_"
        s = ref[t + "sigma"]
        vals = {"x": max(np.max(np.abs(ref[a + k] - ref[t + k]) / s) for k in ("x1", "x2")),
                "r2": np.max(np.abs(ref[a + "r2"] - ref[t + "r2"])),
                "chi2": np.max(np.abs(ref[a + "chi2"] - ref[t + "chi2"])),
                "sigma": np.max(np.abs(ref[a + "sigma"] - s) / s),
                "theta": np.max(np.abs(ref[a + "cov_theta"] - ref[t + "cov_theta"]) / np.outer(s[:12], s[:12])),
                "sd": np.max(np.abs(ref[a + "sd"] - ref[t + "sd"]) / ref[t + "sd"])}
        for k, v in vals.items():
            out[k] = max(out.get(k, 0.0), float(v))
    return out


def jac_in_residual_units():
    src = open(os.path.join(HERE, "literal.py"), encoding="utf-8").read()
    assert src.count("/ (n - 1.0)") == 1
    ns = {"__name__": "planted"}
    exec(compile(src.replace("/ (n - 1.0)", "/ n"), "planted", "exec"), ns)
    K = literal.Kit(os.path.join(ROOT, "task_book", "FITREV1_payload"))
    x0 = K.a["x0"]
    h = literal.steps(x0, K)
    ref = np.load(os.path.join(HERE, "reference.npz"))
    subs = {"literal": {"r_x0": literal.resid(x0, K, "P2"), "J_x0": literal.jac(x0, K, "P2")},
            "FITREV1": np.load(os.path.join(ROOT, "studies", "FITREV1", "answers.npz")),
            "FITREV2": np.load(os.path.join(ROOT, "studies", "FITREV2", "answers.npz")),
            "planted": {"r_x0": ns["resid"](x0, K, "P2"), "J_x0": ns["jac"](x0, K, "P2")}}
    out = {}
    for name, a in subs.items():
        dr = np.abs(np.asarray(a["r_x0"]) - ref["r_x0"])
        dJ = np.abs(np.asarray(a["J_x0"]) - ref["J_x0"])
        out[name] = {"max_abs_dr": float(dr.max()), "e_J": float((dJ * h[None, :]).max()),
                     "of_column_max": float((dJ / np.max(np.abs(ref["J_x0"]), axis=0)).max())}
    return out


def main():
    correct = [by_class(os.path.join(HERE, f)) for f in
               ("compare_literal.json", "compare_FITREV1.json", "compare_FITREV2.json")]
    early = early_stop()
    planted = by_class(os.path.join(HERE, "compare_negative_control.json"))
    ej = jac_in_residual_units()
    rows = []
    for key, label in CLASSES:
        c = [d[key] for d in correct]
        fixed = key in ("r_x0", "r_xt", "J_x0")
        rows.append({"class": key, "label": label, "correct_each": c, "correct": max(c),
                     "early_stop": None if fixed else early[key], "planted": planted[key],
                     "planted_over_correct": planted[key] / max(c),
                     "planted_over_early": None if fixed else planted[key] / early[key]})
    c = [ej[n]["e_J"] for n in ("literal", "FITREV1", "FITREV2")]
    rows.insert(3, {"class": "J_x0 * step", "label": "Jacobian x step (residual units)", "correct_each": c,
                    "correct": max(c), "early_stop": None, "planted": ej["planted"]["e_J"],
                    "planted_over_correct": ej["planted"]["e_J"] / max(c), "planted_over_early": None})
    L1 = all(ej[n]["e_J"] <= 3 * ej[n]["max_abs_dr"] for n in ("literal", "FITREV1", "FITREV2"))
    col = next(r for r in rows if r["class"] == "J_x0")
    L2 = rows[3]["planted_over_correct"] > 100 and col["planted_over_correct"] < 20
    json.dump({"rows": rows, "jacobian": ej, "L1": bool(L1), "L2": bool(L2)},
              open(os.path.join(HERE, "lines_by_class.json"), "w"), indent=1)
    for r in rows:
        print("%-34s correct %.1e  early %s  planted %.1e  planted/correct %.3g  planted/early %s" % (
            r["label"], r["correct"], "   -   " if r["early_stop"] is None else "%.1e" % r["early_stop"],
            r["planted"], r["planted_over_correct"],
            "-" if r["planted_over_early"] is None else "%.2f" % r["planted_over_early"]))
    print("L1", L1, "L2", L2)
    plot(rows)


def plot(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
    BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
    plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans", "axes.edgecolor": AXIS,
                         "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK})
    fig, ax = plt.subplots(figsize=(11.5, 5.8), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    y = np.arange(len(rows))[::-1]
    for yi, r in zip(y, rows):
        ax.plot([r["correct"], r["planted"]], [yi, yi], color=GRID, lw=2, zorder=1)
        ax.scatter(r["correct"], yi, s=70, color=BLUE, zorder=3, edgecolor=SURFACE, linewidth=1.5)
        if r["early_stop"] is not None:
            ax.scatter(r["early_stop"], yi, s=70, color=AQUA, marker="D", zorder=3, edgecolor=SURFACE,
                       linewidth=1.5)
        ax.scatter(r["planted"], yi, s=70, color=ORANGE, marker="s", zorder=3, edgecolor=SURFACE, linewidth=1.5)
        ratio = r["planted_over_correct"] if r["early_stop"] is None else r["planted_over_early"]
        what = "planted / correct" if r["early_stop"] is None else "planted / early stop"
        ax.text(3e-1, yi, "%s  %.2g" % (what, ratio), va="center", ha="left", fontsize=9, color=INK2)
    ax.set_xscale("log")
    ax.set_xlim(1e-14, 1e2)
    ax.set_yticks(y)
    ax.set_yticklabels([r["label"] for r in rows])
    ax.set_xlabel("largest difference from the reference (each class in its own unit)")
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    h = [plt.Line2D([], [], marker="o", color="none", markerfacecolor=BLUE, markersize=9,
                    label="worst of three correct implementations"),
         plt.Line2D([], [], marker="D", color="none", markerfacecolor=AQUA, markersize=8,
                    label="stopping early (tolerance 1e-2 handed in as 1e-4)"),
         plt.Line2D([], [], marker="s", color="none", markerfacecolor=ORANGE, markersize=8,
                    label="planted error (variance with n for n - 1)")]
    ax.legend(handles=h, loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=3, frameon=False, fontsize=9)
    fig.suptitle("What each class of array can tell apart", x=0.01, y=1.04, ha="left", fontsize=13,
                 fontweight="bold")
    out = os.path.join(ROOT, "figures", "2026-12-02_fitrev1_kit")
    os.makedirs(out, exist_ok=True)
    fig.savefig(os.path.join(out, "lines_by_class.png"), dpi=160, facecolor=SURFACE, bbox_inches="tight")


if __name__ == "__main__":
    main()
