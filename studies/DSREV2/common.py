import numpy as np

OUT = "C:/Users/AhrixMarin/Desktop/otus_program/studies/DSREV2/"
PI = np.pi
M2 = 0.1056583745 * 0.1056583745
KB = 0.299792458e-2 * 3.8
ZP = dict(m0=91.1876, lo=81.0, hi=101.0, tau=0.25)
JP = dict(m0=3.0969, lo=2.95, hi=3.25, tau=0.00375)
HW = np.load(OUT + "payload/nd_windows.npz")


def wrap(f):
    return (f + PI) % (2 * PI) - PI


def sig(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -700, 700)))


def soft(m, lo, hi, tau):
    return sig((m - lo) / tau) * sig((hi - m) / tau)


def mass2(p1, e1, f1, p2, e2, f2):
    E1 = np.sqrt((p1 * np.cosh(e1)) ** 2 + M2)
    E2 = np.sqrt((p2 * np.cosh(e2)) ** 2 + M2)
    dot = p1 * p2 * (np.cos(f1 - f2) + np.sinh(e1) * np.sinh(e2))
    return np.sqrt(np.maximum(2.0 * M2 + 2.0 * (E1 * E2 - dot), 0.0))


def ie(eta):
    return np.clip(np.floor((eta + 2.4) / 0.6), 0, 7).astype(np.int64)


_PI6 = PI / 6
def jb(phi):
    return np.clip(np.floor((phi + PI) / _PI6), 0, 11).astype(np.int64)


def rowkey(etap, phip, etam, phim):
    iep, jbp, iem, jbm = ie(etap), jb(phip), ie(etam), jb(phim)
    row = ((iep * 12 + jbp) * 8 + iem) * 12 + jbm
    key = (iep * 8 + iem) * 12 + ((jbm - jbp) % 12)
    return row, key


def window_s(m, key, wi, hw, P):
    if wi == 0:
        return soft(m, P["lo"], P["hi"], P["tau"])
    hs = hw[wi - 1][key]
    fin = np.isfinite(hs)
    hs0 = np.where(fin, hs, 1.0)
    s = soft(m, P["m0"] - hs0, P["m0"] + hs0, 0.025 * hs0)
    return np.where(fin, s, 0.0)


def fill(out, row, fold, m, key, w, hw, P):
    idx = fold * 9216 + row
    x = m - P["m0"]
    for wi in range(4):
        s = window_s(m, key, wi, hw, P) * w
        s2 = s * s
        qs = [s, s * x, (s * x) * x, s2, s2 * x, (s2 * x) * x, s2 * x ** 3, s2 * x ** 4]
        for a, q in enumerate(qs):
            out[:, :, wi, a] += np.bincount(idx, weights=q, minlength=92160).reshape(10, 9216)
