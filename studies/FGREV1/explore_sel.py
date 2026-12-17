import os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fgrev1_core as C

ROOT = r"D:\otus_program_data\fgrev1_kit\smoke\inputs"
OUT = os.path.dirname(os.path.abspath(__file__))
cfg = C.load_config(ROOT)
x1 = np.load(os.path.join(ROOT, "x_pass1.npy"))

for blk in ["Z", "J"]:
    t0 = time.time()
    d = C.load_block(ROOT, blk)
    os_, ss, band, hw = C.load_data(ROOT, blk)
    b = cfg["blocks"][blk]
    m0, lo, hi, tau = b["m0"], b["lo"], b["hi"], b["tau"]
    n = len(d["r_p"])
    r1 = C.pass_rows(d, None)
    r2 = C.pass_rows(d, x1)
    m0mass = C.pair_kinematics(np.zeros(9312), d)
    xi = m0mass - m0
    ws = d["w"] * C.soft_window(m0mass, lo, hi, tau)
    s0 = np.bincount(r2, weights=ws, minlength=9216)
    s2 = np.bincount(r2, weights=ws * ws, minlength=9216)
    neff = np.where(s2 > 0, s0 * s0 / np.maximum(s2, 1e-300), 0.0)
    A = os_[:, 0, 0:6]
    s0d = A[:, 0]
    md = np.where(s0d > 0, A[:, 1] / np.maximum(s0d, 1e-300), np.nan)
    vd = (A[:, 5] - 2 * md * A[:, 4] + md * md * A[:, 3]) / np.maximum(s0d, 1e-300) ** 2
    valid = (s0d >= 100) & (neff >= 100) & np.isfinite(vd) & (vd > 0)
    bins = np.where(valid)[0]
    print(blk, "pairs", n, "pass1 rows uniq", len(np.unique(r1)), "pass2 uniq", len(np.unique(r2)))
    print("  data rows s0d>0", np.count_nonzero(s0d), "valid", len(bins), "sum s0d", s0d[bins].sum())
    iep = bins // (12 * 8 * 12)
    rem = bins % (12 * 8 * 12)
    jp = rem // (8 * 12)
    rem2 = rem % (8 * 12)
    ien = rem2 // 12
    jn = rem2 % 12
    key = (iep * 8 + ien) * 12 + ((jn - jp) % 12)
    gkeys = np.unique(key)
    print("  groups", len(gkeys), "keys increasing", bool(np.all(np.diff(gkeys) > 0)))
    # pairs in valid rows
    row2pos = -np.ones(9216, dtype=np.int64)
    row2pos[bins] = np.arange(len(bins))
    pos = row2pos[r2]
    inv = pos >= 0
    print("  pairs in valid pass2 rows", int(inv.sum()), "fraction", inv.mean())
    # pairs per valid row
    cnt = np.bincount(pos[inv], minlength=len(bins))
    print("  min pairs per valid row", int(cnt.min()), "max support cells?")
    # group sizes
    grp_of_row = np.searchsorted(gkeys, key)
    gp = grp_of_row[pos[inv]]
    gsz = np.bincount(gp, minlength=len(gkeys))
    print("  min valid rows per group", int(gsz.min()), "max", int(gsz.max()))
    # support per row: unique E cells
    cp = d["cell_p"][inv]
    print("  time", round(time.time() - t0, 2))
