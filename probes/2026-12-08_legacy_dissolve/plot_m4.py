# -*- coding: utf-8 -*-
"""M4's figure: where legacy\\ went (files and bytes by destination) and the E: data copied to D:.

Inputs (read-only): _merge/M4_legacy_dissolve/inventory_before.json (every legacy file and its size before the move),
the move map (m4.movemap(m4.unit_map()).resolve), and the copy logs (m4.verify_pairs(): the E: sources and their D:
copies, files and bytes).  Output: figures/2026-12-08_legacy_dissolve/m4_destinations.png.
"""
import collections
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = r"C:\Users\AhrixMarin\Desktop\otus_program"
H = os.path.join(ROOT, "_merge", "M4_legacy_dissolve")
sys.path.insert(0, H)
sys.argv = ["m4.py"]
import m4  # noqa: E402  (imported for its data functions; runs no step)

INK, INK2, GRID, AXIS, BLUE, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#257de0", "#ffffff"
B = "\\"


def rows():
    mm = m4.movemap(m4.unit_map())
    files, size = collections.Counter(), collections.Counter()
    for rel, s in m4.load("inventory_before.json").items():
        new = mm.resolve(rel)
        if new.lower().startswith(m4.WS.lower() + B):
            parts = new[len(m4.WS) + 1:].split(B)
            key = parts[0] if parts[0] in ("src", "tests") else parts[0] + B + parts[1]
        else:
            key = new[:3] + new[3:].split(B)[0] + "  (from C:)"
        files[key] += 1
        size[key] += s
    for p in m4.verify_pairs():
        if p["src"].upper().startswith("E:"):
            key = "D:" + B + p["dst"][3:].split(B)[0] + "  (from E:)"
            files[key] += p["files"]
            size[key] += p["bytes"]
    return sorted(files, key=lambda k: size[k]), files, size


def main():
    keys, files, size = rows()
    gb = [size[k] / 1e9 for k in keys]
    nf = [files[k] for k in keys]
    y = range(len(keys))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 8.2), sharey=True, facecolor=SURFACE,
                                 gridspec_kw={"wspace": 0.06})
    for ax, val, xlabel, lab_min, fmt in ((a1, gb, "size (GB, log scale)", 1.0, "{:.1f} GB"),
                                          (a2, nf, "files (log scale)", 1000, "{:,}")):
        ax.barh(list(y), val, height=0.62, color=BLUE, zorder=2)
        ax.set_xscale("log")
        ax.set_facecolor(SURFACE)
        ax.grid(axis="x", color=GRID, linewidth=0.8, zorder=0)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color(AXIS)
        ax.tick_params(colors=INK2, labelsize=9, length=0)
        ax.set_xlabel(xlabel, color=INK2, fontsize=10)
        for yi, v in zip(y, val):
            if v >= lab_min:
                ax.text(v * 1.15, yi, fmt.format(v), va="center", ha="left", fontsize=8.5, color=INK)
        ax.set_xlim(min(v for v in val if v > 0) / 3, max(val) * 8)
    a1.set_yticks(list(y))
    a1.set_yticklabels([k.replace(B, "/") for k in keys], fontsize=9, color=INK)
    tot_files, tot_gb = sum(nf), sum(gb)
    fig.suptitle("M4: legacy/ taken apart by type, and the E: data moved to D:", x=0.02, ha="left", fontsize=13,
                 color=INK, fontweight="bold")
    fig.text(0.02, 0.935, "%s files, %.1f GB (legacy/ before the move: 33,199 files, 96.1 GB; E: sources: 3,036 files, "
             "117.9 GB). Every D: copy checked file by file (sha256 on both sides)." % (f"{tot_files:,}", tot_gb),
             fontsize=9.5, color=INK2)
    pd = os.path.join(H, "purge_done.json")
    if os.path.exists(pd):
        st = m4.load("purge_done.json")
        fate = ("Originals of the data deleted by the purge after the third smoke passed: %d sources, every file "
                "(%s) read again on both sides and equal to the copy log first." % (len(st.get("deleted", [])),
                                                                                    f"{st.get('checked_files', 0):,}"))
    else:
        fate = "Originals of the data not deleted yet: the purge waits for a passing smoke."
    fig.text(0.02, 0.012, "Sources: _merge/M4_legacy_dissolve/inventory_before.json, the move map, the copy logs "
             "(logs/).\n" + fate, fontsize=8.5, color=INK2, linespacing=1.5)
    out_dir = os.path.join(ROOT, "figures", "2026-12-08_legacy_dissolve")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "m4_destinations.png")
    fig.subplots_adjust(left=0.25, right=0.98, top=0.9, bottom=0.1)
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    print(out, len(keys), "rows", tot_files, "files", round(tot_gb, 2), "GB")


if __name__ == "__main__":
    main()
