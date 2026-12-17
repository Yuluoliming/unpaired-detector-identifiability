import os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fgrev1_core as C
import fgrev1_eval as E

ROOT = r"D:\otus_program_data\fgrev1_kit\smoke\inputs"
cfg = C.load_config(ROOT)
x1 = np.load(os.path.join(ROOT, "x_pass1.npy"))
xs = np.load(os.path.join(ROOT, "x_stored.npy"))
scale = np.load(os.path.join(ROOT, "scale.npy"))

for blk in ["Z", "J"]:
    t0 = time.time()
    d = C.load_block(ROOT, blk)
    data = C.load_data(ROOT, blk)
    su = E.build_setup(d, data, cfg, blk, x1)
    t1 = time.time()
    print(blk, "setup", round(t1 - t0, 2), "s  npos", su["npos"], "G", su["G"],
          "sel", len(su["sel"]), "ok", int(su["ok"].sum()))
    ev = E.block_eval(np.zeros(9312), d, su)
    t2 = time.time()
    print("  eval zero", round(t2 - t1, 2), "s")
    parts = E.chi2_parts(ev, su)
    print("  chi2 phi/mean/var", [round(p, 6) for p in parts[:3]])
    print("  S10 ratio", float(su["S0_data"].sum()) / max(float(ev["s0r"].sum()), 1e-30))
    # S2 row sum
    print("  S2 row-ish", float(ev["s0r"].sum()))
    # group zero vs layer
    print("  neff_layer min/max", float(su["neff_layer"][su["ok"]].min()), float(su["neff_layer"].max()))
    # jacobian timing
    evj = E.block_eval(xs, d, su, need_jac=True)
    t3 = time.time()
    print("  eval stored+jac", round(t3 - t2, 2), "s; nnz", evj["Jrow"].nnz, evj["Jmu"].nnz, evj["Jv"].nnz)
    # chain gradient FD check, one pair and one coordinate at a time
    rng = np.random.default_rng(0)
    idx = np.sort(rng.choice(len(d["r_p"]), 12, replace=False))
    mass, gr = C.pair_kinematics(xs, d, idx, need_grad=True)
    cp = d["cell_p"][idx].astype(np.int64); cn = d["cell_n"][idx].astype(np.int64)
    ep = cp // 96; en = cn // 96
    coords = [(0, cp, gr[0]), (4608, cp, gr[1]), (9216, ep, gr[2]), (9264, ep, gr[3]),
              (0, cn, gr[4]), (4608, cn, gr[5]), (9216, en, gr[6]), (9264, en, gr[7])]
    worst = 0.0
    for k, (off, cellarr, g) in enumerate(coords):
        for a in range(len(idx)):
            cell = int(cellarr[a])
            h = 1e-6 * max(1.0, abs(float(xs[off + cell])))
            xp = xs.copy(); xm = xs.copy()
            xp[off + cell] += h; xm[off + cell] -= h
            mp = C.pair_kinematics(xp, d, idx[a:a + 1])
            mm = C.pair_kinematics(xm, d, idx[a:a + 1])
            fd = (mp - mm) / (2 * h)
            err = abs(g[a] - fd[0]) / max(abs(g[a]), 1e-30)
            worst = max(worst, float(err))
    print("  chain grad worst rel err", worst)
