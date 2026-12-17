# -*- coding: utf-8 -*-
"""Inputs, reference answers and comparisons for the independent second implementations of
   - the same-sign template background   (REV15 DeepSeek, REV16 Sonnet),
   - the Z weight, third version         (REV17 DeepSeek, REV18 Sonnet).
The second implementers must not read this folder.  The inputs go to D:/otus_program_data/
weights_background_review_kit/ ; the reference answers stay here.

The inputs are made with the seeds of the probes they come from (ss_template.py, z_weights_v3.py), so that the
reference answers are those probes' numbers again (checked below).  They are probe-level: a later formal run
has its own seeds, and the second implementations are then run again on its inputs.

usage: python -B make_kits.py bkg             (GPU: the signal histograms; reference answers; check)
       python -B make_kits.py z               (GPU: the kernel pass; reference answers; check)
       python -B make_kits.py hashes <kit>    (inputs_sha256.txt of kit "bkg" or "z")
       python -B make_kits.py compare <kit> <folder with answers.npz>
"""
import glob
import hashlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
KIT = "D:/otus_program_data/weights_background_review_kit"


def sha256(path, norm=False):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        if norm:
            h.update(f.read().replace(b"\r\n", b"\n"))
        else:
            for blk in iter(lambda: f.read(4 << 20), b""):
                h.update(blk)
    return h.hexdigest()


# ----------------------------------------------------------------------------------------------- background
def bkg():
    import torch
    sys.path.insert(0, os.path.join(ROOT, "probes", "2026-11-28_background_unified"))
    import ss_template as ST
    os.makedirs(os.path.join(KIT, "bkg"), exist_ok=True)
    ST.GG.setup()
    zpool, jpool, jw = ST.pools()
    share = {"Z": ST.model_hist("Z", zpool, None, [74190901])}
    del zpool
    torch.cuda.empty_cache()
    share["J"] = ST.model_hist("J", jpool, jw, [74190902])
    np.savez(os.path.join(KIT, "bkg", "signal_shapes.npz"), Z_hist=share["Z"], J_hist=share["J"], Z_cells=np.array(ST.SETUP["Z"]["cells"]), J_cells=np.array(ST.SETUP["J"]["cells"]),
             Z_edges=ST.SETUP["Z"]["edges"], J_edges=ST.SETUP["J"]["edges"])
    with open(os.path.join(ROOT, "probes", "2026-11-28_background_unified", "ss_template.json"), encoding="utf-8") as f:
        probe = json.load(f)["data"]
    ref, worst = {}, 0.0
    for R in ("Z", "J"):
        c, win, lo, hi, x = ST.masks(R)
        d_os, d_ss = ST.data_hist(R, "dimuon_pairs_v1"), ST.data_hist(R, "dimuon_pairs_ss_v1")
        ref[R + "_os_hist"], ref[R + "_ss_hist"] = d_os, d_ss
        acc = {}
        for i, cell in enumerate(ST.SETUP[R]["cells"]):
            f = share[R][i] / share[R][i].sum()
            for level, tilt in (("const", False), ("linear", True)):
                r = ST.solve(d_os[i], f, d_ss[i], lo | hi, win, x, tilt)
                n, mu, var = ST.moments(r["bkg_bins"], c, win)
                vals = {"n_s": r["n_s"], "k0": r["k0"], "chi2": r["chi2"], "bkg_count": n, "bkg_mean": mu, "bkg_variance": var}
                if tilt:
                    vals["k1"] = r["k1"]
                for k, v in vals.items():
                    acc.setdefault("%s_%s_%s" % (R, level, k), []).append(v)
                worst = max(worst, abs(n / d_os[i][win].sum() - probe[R][str(cell)]["share_k_" + level]))
            for side, use in (("low", lo), ("high", hi)):
                r = ST.solve(d_os[i], f, d_ss[i], use, win, x, False)
                acc.setdefault("%s_%s_k0" % (R, side), []).append(r["k0"])
                acc.setdefault("%s_%s_k0_error" % (R, side), []).append(r["k0_error"])
                worst = max(worst, abs(r["k0"] - probe[R][str(cell)]["k_%s_side" % side]))
        ref.update({k: np.array(v) for k, v in acc.items()})
    np.savez(os.path.join(HERE, "reference_bkg.npz"), **ref)
    print("background: %d reference arrays ; largest difference to ss_template.json (shares and side k): %.1e" % (len(ref), worst))


# ----------------------------------------------------------------------------------------------- hashes, compare
def hashes(kit):
    payloads = {"bkg": ("REV15_payload", "REV16_payload"), "z": ("REV17_payload", "REV18_payload"), "j": ("REV19_payload", "REV20_payload")}[kit]
    files = sorted(glob.glob(os.path.join(KIT, kit, "**", "*"), recursive=True))
    base = KIT
    if kit == "z":                                   # all paths relative to D:/otus_program_data ; the generator files too
        base = os.path.dirname(KIT)
        files += sorted(glob.glob(os.path.join(base, "ZTG1-r", "part_*.bin")))[:24] + sorted(glob.glob(os.path.join(base, "ZTG1-r", "full_*.bin")))
    lines = ["%s  %s" % (sha256(p), os.path.relpath(p, base).replace("\\", "/")) for p in files if os.path.isfile(p)]
    for pl in payloads:
        with open(os.path.join(ROOT, "task_book", pl, "inputs_sha256.txt"), "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(lines) + "\n")
        print(pl, "inputs_sha256.txt", sha256(os.path.join(ROOT, "task_book", pl, "inputs_sha256.txt"), True), "README", sha256(os.path.join(ROOT, "task_book", pl, "README_FOR_THE_SECOND_IMPLEMENTER.md"), True))
    print("\n".join(lines))


def compare(kit, folder):
    ref = np.load(os.path.join(HERE, "reference_%s.npz" % kit))
    path = os.path.join(folder, "answers.npz")
    ans = np.load(path)
    out = {"folder": folder, "missing": sorted(set(ref.files) - set(ans.files)), "extra": sorted(set(ans.files) - set(ref.files)), "arrays": {}}
    for k in ref.files:
        if k not in ans.files:
            continue
        a, b = np.asarray(ans[k], dtype=np.float64), np.asarray(ref[k], dtype=np.float64)
        if a.shape != b.shape:
            out["arrays"][k] = {"shape": [list(a.shape), list(b.shape)]}
            continue
        diff = np.abs(a - b)
        scale = np.maximum(np.abs(b), 1e-300)
        out["arrays"][k] = {"largest_absolute": float(np.nanmax(diff)), "largest_relative": float(np.nanmax(diff / scale)), "not_finite": int((~np.isfinite(a)).sum())}
    bad = {k: v for k, v in out["arrays"].items() if "shape" in v or v["largest_relative"] > 1e-6}
    out["arrays_compared"], out["arrays_beyond_1e-6_relative"] = len(out["arrays"]), sorted(bad)
    name = os.path.basename(os.path.normpath(folder))
    with open(os.path.join(HERE, "compare_%s.json" % name), "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, indent=1)
    print("%s: %d arrays compared, missing %d, extra %d, beyond 1e-6 relative: %d" % (name, len(out["arrays"]), len(out["missing"]), len(out["extra"]), len(bad)))
    for k in sorted(out["arrays"], key=lambda k: -out["arrays"][k].get("largest_relative", np.inf))[:12]:
        print("   %-28s %s" % (k, out["arrays"][k]))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    step = sys.argv[1]
    if step == "bkg":
        bkg()
    elif step == "z":
        import make_kit_z
        make_kit_z.main(KIT, HERE)
    elif step == "hashes":
        hashes(sys.argv[2])
    elif step == "compare":
        compare(sys.argv[2], sys.argv[3])
