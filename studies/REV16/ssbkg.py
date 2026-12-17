import sys, glob, numpy as np
sys.stdout.reconfigure(encoding="utf-8")
ROOT = r"C:\Users\AhrixMarin\Desktop\otus_program"
ETA_E = np.array([0.0, 0.6, 1.2, 1.8, 2.4]); PT_E = np.array([3.5, 5, 8, 15, 40, 200.0])

def binidx(v, e):
    v = np.asarray(v, float)
    i = np.searchsorted(e, v, side="right") - 1
    return np.where((v >= e[0]) & (v < e[-1]), i, -1)

def cell_of(pt1, eta1, pt2, eta2):
    pt1, eta1, pt2, eta2 = [np.asarray(a, float) for a in (pt1, eta1, pt2, eta2)]
    ok = (pt1 > 3.5) & (pt2 > 3.5) & (np.abs(eta1) < 2.4) & (np.abs(eta2) < 2.4)
    ie = binidx((np.abs(eta1) + np.abs(eta2)) / 2, ETA_E)
    ip = binidx((pt1 + pt2) / 2, PT_E)
    ok &= (ie >= 0) & (ip >= 0)
    return np.where(ok, ie * 5 + ip, -1)

SPEC = {
 "Z": dict(cells=[4, 8, 9, 13, 14, 19], lo=60.0, hi=120.0, nb=60, ctl=[(60, 76), (106, 120)], win=(81, 101), M=90.0, H=30.0, extra=False),
 "J": dict(cells=[2, 3, 7, 8, 12, 13, 17, 18], lo=2.60, hi=3.55, nb=95, ctl=[(2.70, 2.90), (3.30, 3.50)], win=(2.95, 3.25), M=3.075, H=0.475, extra=True),
}

def edges(r):
    s = SPEC[r]
    if r == "J":
        return np.array([round(2.60 + 0.01 * i, 2) for i in range(96)])
    return np.arange(61, dtype=float) + 60.0

def regions(r):
    s = SPEC[r]; e = edges(r); c = (e[:-1] + e[1:]) / 2
    ins = lambda a, b: (c > a) & (c < b)
    low = ins(*s["ctl"][0]); high = ins(*s["ctl"][1]); win = ins(*s["win"])
    return c, low, high, win, (c - s["M"]) / s["H"]

def fit(d, t, f, fitmask, win, c, x, linear, iters=3):
    """d,t,f over all bins; returns dict."""
    fb = np.where(fitmask)[0]
    cols = [f, t] + ([t * x] if linear else [])
    A = np.array([[col[fb] for col in cols]]).squeeze(0).T if False else np.column_stack([col[fb] for col in cols])
    Aw = np.array([col[win].sum() for col in cols])[None, :]
    A = np.vstack([A, Aw])
    y = np.append(d[fb], d[win].sum())
    var = np.maximum(y, 1.0)
    for _ in range(iters):
        w = 1.0 / var
        C = np.linalg.inv(A.T @ (A * w[:, None]))
        co = C @ (A.T @ (w * y))
        k = co[1] + (co[2] * x if linear else 0.0)
        tv = k ** 2 * t
        var = np.maximum(y, 1.0) + np.append(tv[fb], tv[win].sum())
    res = y - A @ co
    chi2 = float(np.sum(res ** 2 / var))
    b = k * t
    return dict(co=co, C=C, chi2=chi2, n=len(y), b=b)

def bkg_moments(b, c, win):
    bw, cw = b[win], c[win]
    cnt = bw.sum(); mean = (bw * cw).sum() / cnt
    var = (bw * (cw - mean) ** 2).sum() / cnt
    return cnt, mean, var

def hist_resonance(r, kind):
    s = SPEC[r]; e = edges(r); cells = s["cells"]
    sub = {"os": "dimuon_pairs_v1", "ss": "dimuon_pairs_ss_v1"}[kind]
    files = sorted(glob.glob("D:/otus_program_data/dimuon_anchor/datasets\\" + sub + "\part-*.npz"))
    H = np.zeros((len(cells), s["nb"])); sel = np.zeros(len(cells), dtype=np.int64)
    for fn in files:
        z = np.load(fn)
        m = z["m"].astype(float); nM = z["nMuon"]
        pt1 = z["pt1"].astype(float); eta1 = z["eta1"].astype(float); pt2 = z["pt2"].astype(float); eta2 = z["eta2"].astype(float)
        ok = (nM == 2) & (m >= s["lo"]) & (m < s["hi"])
        if s["extra"]:
            ok &= (np.minimum(pt1, pt2) >= 8) & (np.maximum(pt1, pt2) >= 13)
        cl = cell_of(pt1, eta1, pt2, eta2)
        for ic, cc in enumerate(cells):
            mm = m[ok & (cl == cc)]
            sel[ic] += mm.size
            bi = np.searchsorted(e, mm, side="right") - 1
            bi = bi[(bi >= 0) & (bi < s["nb"])]
            H[ic] += np.bincount(bi, minlength=s["nb"])
        del z
    return H, sel, len(files)
