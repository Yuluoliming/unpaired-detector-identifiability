"""Residuals of every row at the four 'main' solutions of gt_run.py (one per window), stored for reading on the CPU.

PROBE.  For each window (frozen, 1.5, 2, 2.5 sigma68): the chains are pointed at that window's solution (gt_run.py
solved its second pass with the rows at the FIRST-pass solution, which is not stored; the two differ by less than the
'largest_move_in_posterior_errors' stored with each run, so the chi2 here can differ from gt_run.json in the last
digits; the known answer KR1 says by how much), the blocks are built as gt_run.py builds them, and per block are
stored: the whitened phi-row residuals with their row numbers and groups, and for the group rows the data's and the
model's mean and variance with the weights.

Known answer KR1: the three chi2 of each block at each window, recomputed here, agree with gt_run.json within 1.0
(absolute) -- they are sums over a few hundred to a few thousand rows of order 1.

usage: python -B gt_resid.py      (GPU; about one minute)
"""
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(PROBES, "2026-12-04_scale_prior"))
sys.path.insert(0, os.path.join(PROBES, "2026-12-04_network_step2_direction_term"))
import sp_prior as SP  # noqa: E402
import nt_run as R  # noqa: E402
import gt_common as G  # noqa: E402

M, FF, ND = R.M, R.FF, R.ND
DA = FF.DA
T64, TAG = M.T64, M.TAG
KSS = 1.75
KEYS = {"frozen": "main_frozen", "n1.5": "main_n1p5", "n2.0": "main_n2p0", "n2.5": "main_n2p5"}
RUNS = {"frozen": "main_frozen", "n1.5": "main_n1.5", "n2.0": "main_n2.0", "n2.5": "main_n2.5"}


def main():
    t0 = time.time()
    maps = M.load_map()
    chz, chj = M.build_chain("Z", maps), M.build_chain("J", maps)
    k = DA.model_kinematics(ND.NJ.RES["Z"]["cache"])
    chz.w = chz.w * T64(G.pair_pass(G.load_map(os.path.join(HERE, "gt_pass_map.npz")), k["ptp"], k["ep"], k["ptn"], k["en"]))
    SP.install("wide")
    fields = np.load(os.path.join(HERE, "gt_fields%s.npz" % TAG))
    rec = json.load(open(os.path.join(HERE, "gt_run%s.json" % TAG), encoding="utf-8"))["runs"]
    save, out = {}, {"label": "probe; residuals at the solutions of gt_run.py", "windows": {}}
    worst = 0.0
    for wi, wname in enumerate(ND.WNAME):
        if KEYS[wname] not in fields.files:
            continue
        x = T64(fields[KEYS[wname]])
        for ch in (chz, chj):
            ch.mode = M.MAIN
            ch.set_split(True)
            ch.point(x)
        blocks = [ND.BlockD("Z", chain=chz, var="_glob"), ND.BlockD("J", chain=chj, var="_rule")]
        data = [blocks[0].data(wi, kss=KSS), blocks[1].data(wi)]
        o = out["windows"][wname] = {}
        for B, d, tag, i in zip(blocks, data, "ZJ", (0, 1)):
            st = B.stats(x)
            c = B.chi2(st, d)
            ref = rec[RUNS[wname]]["chi2"][i]
            worst = max(worst, max(abs(a - b) for a, b in zip(c, ref)))
            o[tag] = {"chi2": c, "chi2_gt_run": ref, "phi_rows": int(B.nrow), "groups": int(B.G), "groups_used": int(d["ok"].sum())}
            p = "%s_%s_" % (tag, wname.replace(".", "p"))
            cpu = lambda t: t.detach().cpu().numpy()
            save[p + "row_white"] = cpu(B.white(d["y_r"] - st["mean"], d["w_r"]))
            save[p + "row_bin"], save[p + "row_group"], save[p + "gkey"] = B.bins, B.g_np, B.gkey
            save[p + "ok"], save[p + "S0"] = np.asarray(d["ok"]), np.asarray(d["S0"])
            for kk in ("mu", "v"):
                save[p + kk + "_data"], save[p + kk + "_model"], save[p + kk + "_w"] = cpu(d["y_" + kk]), cpu(st[kk]), cpu(d["w_" + kk])
            save[p + "neff_model"] = cpu(st["neff"])
            print("%s %s: chi2 here %s ; gt_run %s" % (tag, wname, " ".join("%.2f" % v for v in c), " ".join("%.2f" % v for v in ref)), flush=True)
        del blocks, data, x
        torch.cuda.empty_cache()
    out["KR1"] = {"largest_chi2_difference": worst, "pass": bool(worst < 1.0)}
    out["wall_s"] = time.time() - t0
    np.savez_compressed(os.path.join(HERE, "gt_resid%s.npz" % TAG), **save)
    json.dump(out, open(os.path.join(HERE, "gt_resid%s.json" % TAG), "w", encoding="utf-8"), indent=1)
    print("KR1: %s   (%.0f s)" % (json.dumps(out["KR1"]), time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
