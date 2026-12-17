# -*- coding: utf-8 -*-
"""The figure of the refactor of 2026-12-08: what M3 did to the files, and what the smoke found.
Reads: _merge/M3_desktop_cleanup/{plan_summary,verify}.json, index/M3_MOVE_MAP.csv, dry_run.json, smoke.json.
Writes: figures/2026-12-08_refactor/refactor_smoke.png
"""
import csv
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(ROOT, "figures", "2026-12-08_refactor", "refactor_smoke.png")
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
S1, S2, S3 = "#257de0", "#f47230", "#00b894"          # validated categorical slots 1-3 (all-pairs safe)
FLOOR = 1e-18                                          # where an exact 0.0 is drawn on the log axis


def load(p):
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def main():
    m3 = os.path.join(ROOT, "_merge", "M3_desktop_cleanup")
    with open(os.path.join(ROOT, "index", "M3_MOVE_MAP.csv"), encoding="utf-8") as fh:
        kinds = [r["kind"] for r in csv.DictReader(fh)]
    smoke = load(os.path.join(HERE, "smoke.json"))
    dry = load(os.path.join(HERE, "dry_run.json"))
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4), gridspec_kw={"width_ratios": [1.0, 1.25]})

    # (a) what M3 did, file by file
    ax = axes[0]
    rows = [("code files rewritten\n(old paths -> legacy/, .venv/)", kinds.count("rewritten")),
            ("code files kept byte for byte\n(sha256 recorded by a record)", kinds.count("kept_pinned")),
            ("folders and files moved", kinds.count("move")),
            ("junctions removed / re-pointed / kept", kinds.count("junction_removed") + kinds.count("junction_repointed")
             + kinds.count("junction_kept")),
            ("pins, documents and venv files edited",
             kinds.count("pin_updated") + kinds.count("doc_paths") + kinds.count("venv_edit"))]
    y = list(range(len(rows)))[::-1]
    style(ax)
    ax.barh(y, [r[1] for r in rows], color=S1, height=0.55)
    for yy, (lab, n) in zip(y, rows):
        ax.annotate("{:,}".format(n), (n, yy), xytext=(4, 0), textcoords="offset points", va="center", ha="left",
                    fontsize=8.5, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=8, color=INK)
    ax.set_xscale("symlog", linthresh=10)
    ax.set_xlim(0, 3000)
    ax.set_xlabel("count (symmetric log scale)", fontsize=8.5, color=INK2)
    ax.set_title("(a) M3: the Desktop moved into otus_program/", fontsize=10, color=INK, loc="left")

    # (b) the smoke: the eight anchors refitted against their records
    ax = axes[1]
    style(ax)
    an = smoke["S2"]["anchors"]
    names = list(an)
    y = list(range(len(names)))[::-1]
    series = (("|delta chi2|", "d_chi2", S1, "o"), ("max |delta theta| / sigma", "max_dtheta_over_sigma", S2, "s"),
              ("max |delta sigma / sigma|", "max_dsigma_rel", S3, "D"))
    off = (0.18, 0.0, -0.18)
    for (lab, key, col, mk), dy in zip(series, off):
        vals = [abs(float(an[n][key])) for n in names]
        ax.scatter([max(v, FLOOR) for v in vals], [yy + dy for yy in y], s=36, color=col, marker=mk, label=lab,
                   zorder=3, edgecolor="white", linewidth=1.0)
    ax.axvline(smoke["line"], color=INK2, lw=1.2, ls="--", zorder=2)
    ax.text(smoke["line"] / 1.8, max(y) + 0.75, "pass line 1e-6", fontsize=8, color=INK2, ha="right")
    ax.axvspan(FLOOR / 3, FLOOR * 3, color=GRID, zorder=1)
    ax.text(FLOOR, -0.95, "exactly 0", fontsize=8, color=INK2, ha="center")
    ax.set_xscale("log")
    ax.set_xlim(FLOOR / 10, 1e-2)
    ax.set_ylim(-1.3, max(y) + 1.1)
    ax.set_yticks(y)
    lab = ["{}  ({} s, iters {})".format(n, an[n]["seconds"], "/".join(str(i) for i in an[n]["iters"])) for n in names]
    ax.set_yticklabels(lab, fontsize=8, color=INK)
    ax.set_xlabel("refit minus the stored record", fontsize=8.5, color=INK2)
    s1, s3 = smoke["S1"]["summary"], smoke["S3"]["summary"]
    ax.set_title("(b) smoke: eight anchors, refit vs. record", fontsize=10, color=INK, loc="left")
    ax.legend(fontsize=7.5, frameon=False, loc="center", bbox_to_anchor=(0.45, 0.5), labelcolor=INK)
    fig.text(0.01, 0.01, "Dry run: {}/7 checks pass.  Tests (tests/): {}.  Legacy toolkit tests (legacy/otus_fastsim): {}."
             .format(sum(dry["pass"].values()), s1, s3), fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fig.savefig(OUT, dpi=160)
    return OUT


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    print(main())
