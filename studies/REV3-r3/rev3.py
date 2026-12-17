# REV3-r3: independent recomputation of the FSH1 / FSH2 readings.
# Usage: python -B rev3.py <root>
#   <root> = synthetic input root (SYN) or the project root (real inputs).
# Same code for both roots; no branch distinguishes the two.
#
# All matrix assembly and algebra is done with plain Python lists; numpy is
# used only for loading/reading the JSON values and for nothing else.
import sys
import json
import os
import math

sys.stdout.reconfigure(encoding="utf-8")

ROOT = sys.argv[1]

FILES = {
    "A_Z": os.path.join("studies", "FSH1", "S2_Z.json"),
    "A_J": os.path.join("studies", "FSH1", "S2_J.json"),
    "A_Y": os.path.join("studies", "FSH1", "S2_Y.json"),
    "B_Z": os.path.join("studies", "FSH2", "S2_Z.json"),
    "B_J": os.path.join("studies", "FSH2", "S2_J.json"),
    "N_Z": os.path.join("_audit", "FND5p", "S2_z.json"),
    "N_J": os.path.join("_audit", "FND5p", "S3_jpsi.json"),
}

CACHE = {}
PN = ["a", "kappa", "c", "s", "d", "eps"]


def load(key):
    if key not in CACHE:
        with open(os.path.join(ROOT, FILES[key]), "r", encoding="utf-8") as fh:
            CACHE[key] = json.load(fh)
    return CACHE[key]


def fin(x):
    return x is not None and isinstance(x, (int, float)) and math.isfinite(x)


# ------------------------------------------------------------ linear algebra


def zeros(n, m):
    return [[0.0] * m for _ in range(n)]


def matmul(A, B):
    n = len(A)
    k = len(B)
    m = len(B[0]) if k else 0
    out = zeros(n, m)
    for i in range(n):
        Ai = A[i]
        oi = out[i]
        for t in range(k):
            a = Ai[t]
            if a == 0.0:
                continue
            Bt = B[t]
            for j in range(m):
                oi[j] += a * Bt[j]
    return out


def transpose(A):
    if not A:
        return []
    return [list(col) for col in zip(*A)]


def mat_add(A, B, f=1.0):
    return [[A[i][j] + f * B[i][j] for j in range(len(A[i]))] for i in range(len(A))]


def solve(A, B):
    """Solve A X = B for a square A (Gauss-Jordan with partial pivoting)."""
    n = len(A)
    m = len(B[0])
    M = [[float(A[i][j]) for j in range(n)] + [float(B[i][j]) for j in range(m)] for i in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(M[r][col]))
        if M[piv][col] == 0.0:
            raise ValueError("singular matrix")
        if piv != col:
            M[col], M[piv] = M[piv], M[col]
        pv = M[col][col]
        M[col] = [v / pv for v in M[col]]
        Mc = M[col]
        for r in range(n):
            if r == col:
                continue
            f = M[r][col]
            if f == 0.0:
                continue
            Mr = M[r]
            Mr = [Mr[k] - f * Mc[k] for k in range(n + m)]
            M[r] = Mr
    return [row[n:] for row in M]


def inverse(A):
    n = len(A)
    return solve(A, [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)])


def eigh_sym(M):
    """Cyclic Jacobi eigen-decomposition of a symmetric matrix."""
    n = len(M)
    A = [[float(M[i][j]) for j in range(n)] for i in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            s = 0.5 * (A[i][j] + A[j][i])
            A[i][j] = s
            A[j][i] = s
    V = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    scale = max([abs(A[i][j]) for i in range(n) for j in range(n)] + [1e-300])
    for sweep in range(100):
        off = 0.0
        for i in range(n):
            for j in range(i + 1, n):
                off += A[i][j] * A[i][j]
        if math.sqrt(off) <= 1e-15 * scale:
            break
        for p in range(n):
            for q in range(p + 1, n):
                apq = A[p][q]
                if apq == 0.0:
                    continue
                theta = (A[q][q] - A[p][p]) / (2.0 * apq)
                t = (1.0 if theta >= 0 else -1.0) / (abs(theta) + math.sqrt(theta * theta + 1.0))
                c = 1.0 / math.sqrt(t * t + 1.0)
                s = t * c
                for k in range(n):
                    akp = A[k][p]
                    akq = A[k][q]
                    A[k][p] = c * akp - s * akq
                    A[k][q] = s * akp + c * akq
                for k in range(n):
                    apk = A[p][k]
                    aqk = A[q][k]
                    A[p][k] = c * apk - s * aqk
                    A[q][k] = s * apk + c * aqk
                for k in range(n):
                    vkp = V[k][p]
                    vkq = V[k][q]
                    V[k][p] = c * vkp - s * vkq
                    V[k][q] = s * vkp + c * vkq
    ev = [A[i][i] for i in range(n)]
    return ev, V


def nonneg(M, sigma):
    n = len(M)
    MT = [[sigma[i] * M[i][j] * sigma[j] for j in range(n)] for i in range(n)]
    ev, U = eigh_sym(MT)
    out = zeros(n, n)
    for i in range(n):
        Ui = U[i]
        for j in range(n):
            s = 0.0
            Uj = U[j]
            for t in range(n):
                e = ev[t]
                if e > 0.0:
                    s += Ui[t] * e * Uj[t]
            out[i][j] = s / (sigma[i] * sigma[j])
    return out


def nmats(F, N, k, sigma):
    M = mat_add(F, N, -k)
    return nonneg(M, sigma)


def posterior(Ftot, sigma):
    n = len(sigma)
    A = [[Ftot[i][j] + (1.0 / sigma[i] ** 2 if i == j else 0.0) for j in range(n)] for i in range(n)]
    return inverse(A)


def rho_vec(S, sigma):
    return [math.sqrt(max(S[i][i], 0.0)) / sigma[i] for i in range(len(sigma))]


def diag_quad(v, S):
    """v' S v."""
    n = len(v)
    s = 0.0
    for i in range(n):
        if v[i] == 0.0:
            continue
        row = S[i]
        for j in range(n):
            s += v[i] * row[j] * v[j]
    return s


def merge(m, ngrp):
    if ngrp == 4:
        return [float(x) for x in m]
    return [float(m[k]) + float(m[k + 6]) for k in range(6)] + \
           [float(m[12 + k]) + float(m[18 + k]) for k in range(6)]


def sigvec(ngrp, f=1.0):
    if ngrp == 4:
        per = [2e-3, 0.15, 2e-3, 2e-3, 8e-3, 3e-3]
    else:
        per = [2e-3, 0.15, 2e-3, 8e-3, 3e-3]
    return [p * f for p in per * ngrp]


def names(ngrp):
    return [PN[k] + "_g" + str(g) for g in range(ngrp) for k in range(6)]


def band(rho):
    if rho < 0.5:
        return "data"
    if rho > 0.9:
        return "prior"
    return "partial"


# ----------------------------------------------------------------- blocks


class Block:
    """One resonance's arrays under one binning."""

    def __init__(self, key, sub=None, per=None):
        d = load(key)
        self.res = d["res"]
        arrs = d if sub is None else d["bins"][sub]
        self.cells = [int(c) for c in d["cells"]]
        self.wcell = [float(x) if fin(x) else float("nan") for x in d["weight_cell_range"]]
        self.ncell = len(self.cells)
        self.weight_bin = [float(x) if fin(x) else float("nan") for x in arrs["weight_bin"]]
        self.stats = [[float(x) if fin(x) else float("nan") for x in row] for row in arrs["stats"]]
        self.cov_pair = [[[float(x) if fin(x) else float("nan") for x in row] for row in M] for M in arrs["cov_pair"]]
        self.jac = [[[float(x) if fin(x) else float("nan") for x in row] for row in M] for M in arrs["jac"]]
        self.jac_dev = [[[[float(x) if fin(x) else float("nan") for x in row] for row in M] for M in rep]
                        for rep in arrs["jac_dev"]]
        self.B = len(self.weight_bin)
        if per is None:
            per = self.B // self.ncell
        self.per = per
        self.nrep = len(self.jac_dev)
        self.bin_cell = [b // per for b in range(self.B)]
        self.ok = {}
        self.wpos = [fin(w) and w > 0.0 for w in self.wcell]

    def usable(self, kstats):
        if kstats in self.ok:
            return self.ok[kstats]
        ok = []
        for b in range(self.B):
            good = fin(self.weight_bin[b]) and self.weight_bin[b] > 0.0
            good = good and all(fin(x) for x in self.stats[b])
            good = good and all(fin(x) for row in self.cov_pair[b] for x in row)
            good = good and all(fin(x) for row in self.jac[b] for x in row)
            good = good and all(fin(x) for rep in self.jac_dev for row in rep[b] for x in row)
            ok.append(good)
        self.ok[kstats] = ok
        return ok


def N_Z_counts():
    d = load("N_Z")
    return {str(k): float(v["all"]) for k, v in d["data"]["cell_class_counts"].items()}


def N_J_counts(which):
    d = load("N_J")
    out = {}
    for k, v in d["central"].items():
        if isinstance(v, dict) and which in v and "sig" in v[which]:
            out[str(k)] = (float(v[which]["sig"]), float(v[which]["bs"]))
    return out


# --------------------------------------------- Fisher and noise for one block


def region_V(covs, kstats, kind, sd, fp, fw):
    """V for one region, entries (bin, statistic) x (bin, statistic).

    Covariance: diagonal block b = covs[b].  Floors (J/psi only, added on every
    (bin, bin') entry of the named statistic row/column):
    + (fp*3.0969)^2 on the mass mean, + fw^2 sd_b sd_b' on the mass s.d.
    """
    n = kstats + 1
    nbk = len(covs)
    M = nbk * n
    V = zeros(M, M)
    for b in range(nbk):
        for a in range(n):
            for c in range(n):
                V[b * n + a][b * n + c] = covs[b][a][c]
    if kind == "J" and fp > 0.0:
        z = (fp * 3.0969) ** 2
        for b1 in range(nbk):
            for b2 in range(nbk):
                V[b1 * n][b2 * n] += z
    if kind == "J" and fw > 0.0:
        for b1 in range(nbk):
            for b2 in range(nbk):
                V[b1 * n + 1][b2 * n + 1] += fw * fw * sd[b1] * sd[b2]
    return V


def cell_selection(blk, kind, counts, kstats, count_override, fp, fw):
    n = kstats + 1
    ok_all = blk.usable(kstats)
    out = []
    for c in range(blk.ncell):
        if not blk.wpos[c]:
            continue
        region = str(blk.cells[c])
        if region not in counts:
            continue
        if count_override:
            nc = blk.wcell[c]
        else:
            val = counts[region]
            nc = val[0] if kind == "J" else val
        if not fin(nc) or nc <= 0.0:
            continue
        infl = (1.0 + 2.0 * counts[region][1]) if (kind == "J" and not count_override) else 1.0
        idx = [b for b in range(blk.B) if blk.bin_cell[b] == c]
        sel = []
        nbs = {}
        for b in idx:
            nb = nc * blk.weight_bin[b] / blk.wcell[c]
            if nb >= 100.0 and ok_all[b]:
                sel.append(b)
                nbs[b] = nb
        if not sel:
            continue
        covs = []
        for b in sel:
            M = blk.cov_pair[b]
            assert len(M) >= n and all(len(row) >= n for row in M), (c, b, n, len(M))
            covs.append([[(M[a][cc] / nbs[b]) * infl for cc in range(n)] for a in range(n)])
        sd = [blk.stats[b][1] for b in sel] if kind == "J" else None
        V = region_V(covs, kstats, kind, sd, fp if kind == "J" else 0.0, fw if kind == "J" else 0.0)
        out.append((sel, n, V))
    return out


def jac_matrix(blk, dev, sel, n, ngrp, extra):
    """(nbk*n) x (params + extra): rows = (bin, statistic)."""
    rows = []
    for b in sel:
        for a in range(n):
            if dev is None:
                r = blk.jac[b][a]
            else:
                r = blk.jac_dev[dev][b][a]
            row = merge(r, ngrp)
            for pp in extra:
                row.append(r[2] if a == 2 else 0.0)
            rows.append(row)
    return rows


def block_fisher(blk, kind, counts, ngrp, kstats=3, extra=None, count_override=False, fp=0.0, fw=0.0):
    extra = list(extra or [])
    P = ngrp * 6 + len(extra)
    F = zeros(P, P)
    for sel, n, V in cell_selection(blk, kind, counts, kstats, count_override, fp, fw):
        Vi = inverse(V)
        J = jac_matrix(blk, None, sel, n, ngrp, extra)
        F = mat_add(F, matmul(matmul(transpose(J), Vi), J))
    return F


def block_noise(blk, kind, counts, ngrp, kstats=3, extra=None, count_override=False, fp=0.0, fw=0.0):
    """N = (15/16) * sum_{i=1..16} D_i' V^-1 D_i."""
    extra = list(extra or [])
    P = ngrp * 6 + len(extra)
    N = zeros(P, P)
    for sel, n, V in cell_selection(blk, kind, counts, kstats, count_override, fp, fw):
        Vi = inverse(V)
        for rep in range(blk.nrep):
            D = jac_matrix(blk, rep, sel, n, ngrp, extra)
            N = mat_add(N, matmul(matmul(transpose(D), Vi), D))
    return [[x * ((blk.nrep - 1.0) / blk.nrep) for x in row] for row in N]


def reduce_q(F14, N14, k, sigma14, sq, add=None):
    M = nonneg(mat_add(F14, N14, -k), sigma14)
    M[12][12] += 1.0 / sq ** 2
    M[13][13] += 1.0 / sq ** 2
    if add is not None:
        for i in range(12):
            for j in range(12):
                M[i][j] += add[i][j]
    A = [row[:12] for row in M[:12]]
    B = [row[12:] for row in M[:12]]
    C = [row[12:] for row in M[12:]]
    return mat_add(A, matmul(B, solve(C, transpose(B))), -1.0)


def d_rho(M, sigma, mode):
    D = [4, 10]
    O = [i for i in range(12) if i not in D]
    SD = [sigma[i] for i in D]
    SO = [sigma[i] for i in O]
    FDD = [[M[i][j] for j in D] for i in D]
    FDO = [[M[i][j] for j in O] for i in D]
    FOD = [[M[i][j] for j in D] for i in O]
    FOO = [[M[i][j] for j in O] for i in O]
    for t, i in enumerate(O):
        FOO[t][t] += 1.0 / SO[t] ** 2
    X = solve(FOO, FOD)
    S = [[FDD[i][j] - sum(FDO[i][t] * X[t][j] for t in range(len(O))) for j in range(2)] for i in range(2)]
    e = [1.0 / math.sqrt(2.0), (1.0 if mode == "same" else -1.0) / math.sqrt(2.0)]
    I = max(e[0] * S[0][0] * e[0] + e[0] * S[0][1] * e[1] + e[1] * S[1][0] * e[0] + e[1] * S[1][1] * e[1], 0.0)
    P = e[0] ** 2 / SD[0] ** 2 + e[1] ** 2 / SD[1] ** 2
    return math.sqrt(P / (P + I))


# ---------------------------------------------------------------- printing


def fg(x, n=4):
    if x is None or not math.isfinite(x):
        return "nan"
    return ("{0:." + str(n) + "g}").format(float(x))


def tag(nm_, vals, n=4):
    return " ".join(a + "=" + fg(v, n) for a, v in zip(nm_, vals))


class Ctx:
    def __init__(self):
        self.blocks = {
            "A_Z": Block("A_Z"),
            "A_J": Block("A_J"),
            "A_Y": Block("A_Y"),
            "Bm": Block("B_Z", "merged"),
            "Bs": Block("B_Z", "split"),
            "B_J": Block("B_J", "merged"),
        }
        self.nz = N_Z_counts()
        self.nj = N_J_counts("N2")
        self.njall = N_J_counts("all")
        self._f = {}
        self._n = {}

    def F(self, which, ngrp, kstats, p=3e-4, w=0.03, all_ev=False, override=False):
        ck = (which, ngrp, kstats, p, w, all_ev, override)
        if ck not in self._f:
            if which in ("A_J", "B_J"):
                cnt = self.njall if all_ev else self.nj
                self._f[ck] = block_fisher(self.blocks[which], "J", cnt, ngrp, kstats, fp=p, fw=w)
            else:
                self._f[ck] = block_fisher(self.blocks[which], "Z", self.nz, ngrp, kstats,
                                           count_override=override)
        return self._f[ck]

    def N(self, which, ngrp, kstats, p=3e-4, w=0.03, all_ev=False, override=False):
        ck = (which, ngrp, kstats, p, w, all_ev, override)
        if ck not in self._n:
            if which in ("A_J", "B_J"):
                cnt = self.njall if all_ev else self.nj
                self._n[ck] = block_noise(self.blocks[which], "J", cnt, ngrp, kstats, fp=p, fw=w)
            else:
                self._n[ck] = block_noise(self.blocks[which], "Z", self.nz, ngrp, kstats,
                                          count_override=override)
        return self._n[ck]

    def pair(self, which, ngrp, kstats, p=3e-4, w=0.03, all_ev=False, override=False):
        return (self.F(which, ngrp, kstats, p, w, all_ev, override),
                self.N(which, ngrp, kstats, p, w, all_ev, override))


def main():
    ctx = Ctx()
    nm = names(2)
    nm4 = names(4)
    sig1 = sigvec(2, 1.0)

    def pr(s=""):
        print(s)
        sys.stdout.flush()

    pr("REV3-r3 table, root = " + ROOT)
    pr("")
    for lab in ["A_Z", "A_J", "Bm", "Bs", "B_J"]:
        b = ctx.blocks[lab]
        nb = sum(1 for i in range(b.B) if b.usable(3)[i] and b.wpos[b.bin_cell[i]])
        pr("bins finite & weight_bin>0 (before n_b>=100 cut): " + lab + " " + str(nb) + " of " + str(b.B))
    pr("")

    FzA, NzA = ctx.pair("A_Z", 2, 3)
    FjA, NjA = ctx.pair("A_J", 2, 3)

    # ------------------------------------------------- R7(a)
    pr("=== R7(a) baseline, 2 groups, prior x1, base floors ===")
    r7a = {}
    for dat in ["Z", "J", "both"]:
        for kq, ks in [("withQ", 3), ("noQ", 2)]:
            Fz, Nz = ctx.pair("A_Z", 2, ks)
            Fj, Nj = ctx.pair("A_J", 2, ks)
            if dat == "Z":
                Fd, Nd = Fz, Nz
            elif dat == "J":
                Fd, Nd = Fj, Nj
            else:
                Fd, Nd = mat_add(Fz, Fj), mat_add(Nz, Nj)
            for k in [2, 1, 0]:
                S = posterior(nmats(Fd, Nd, k, sig1), sig1)
                r = rho_vec(S, sig1)
                r7a[(dat, kq, k)] = r
                pr("R7a " + dat + " " + kq + " k=" + str(k) + " rho: " + tag(nm, r))
                if k == 2:
                    pr("R7a " + dat + " " + kq + " k=2 post err: " +
                       " ".join(a + "=" + fg(math.sqrt(S[i][i])) for i, a in enumerate(nm)))
    pr("")

    # ------------------------------------------------- R7(b)
    pr("=== R7(b) four groups, withQ, base floors, prior x1, both ===")
    sig4 = sigvec(4, 1.0)
    Fz4, Nz4 = ctx.pair("A_Z", 4, 3)
    Fj4, Nj4 = ctx.pair("A_J", 4, 3)
    for k in [2, 0]:
        S = posterior(nmats(mat_add(Fz4, Fj4), mat_add(Nz4, Nj4), k, sig4), sig4)
        pr("R7b both 4grp withQ k=" + str(k) + " rho: " + tag(nm4, rho_vec(S, sig4)))
    pr("")

    # ------------------------------------------------- R7(c)
    pr("=== R7(c) floor scan, both withQ, prior x1 ===")
    pr("floor_p floor_w | a_g0 eps_g0 kappa_g0 a_g1 eps_g1 kappa_g1")
    for fp in [0.0, 1e-4, 3e-4, 1e-3]:
        for fw in [0.0, 0.01, 0.03, 0.05, 0.10]:
            Fj, Nj = ctx.pair("A_J", 2, 3, p=fp, w=fw)
            S = posterior(nmats(mat_add(FzA, Fj), mat_add(NzA, Nj), 2, sig1), sig1)
            r = rho_vec(S, sig1)
            pr(fg(fp, 3) + " " + fg(fw, 3) + " | " + " ".join(fg(r[i]) for i in [0, 5, 1, 6, 11, 7]))
    pr("")

    # ------------------------------------------------- R7(d)
    pr("=== R7(d) eigen-direction bands of diag(sigma) F_tot diag(sigma), both withQ ===")

    def eig_bands(k, f):
        sig = sigvec(2, f)
        Ft = nmats(mat_add(FzA, FjA), mat_add(NzA, NjA), k, sig)
        MT = [[sig[i] * Ft[i][j] * sig[j] for j in range(12)] for i in range(12)]
        ev, U = eigh_sym(MT)
        ri = [1.0 / math.sqrt(1.0 + e) for e in ev]
        return ev, U, ri

    for f in [0.5, 1.0, 2.0]:
        ev, U, ri = eig_bands(2, f)
        b = [band(x) for x in ri]
        pr("R7d f=" + fg(f, 2) + " n(data)=" + str(b.count("data")) + " n(prior)=" + str(b.count("prior")) +
           " n(partial)=" + str(b.count("partial")))
        pr("    rho_i sorted: " + " ".join(fg(x, 3) for x in sorted(ri)))
    pr("")

    # ------------------------------------------------- R7(e)
    pr("=== R7(e) J/psi all events, both withQ, base floors ===")
    for k in [2, 1, 0]:
        Fj, Nj = ctx.pair("A_J", 2, 3, all_ev=True)
        S = posterior(nmats(mat_add(FzA, Fj), mat_add(NzA, Nj), k, sig1), sig1)
        r = rho_vec(S, sig1)
        pr("R7e all k=" + str(k) + " rho: " + tag(nm, r))
        pr("R7e all k=" + str(k) + " max|rho - rho_N2| = " +
           fg(max(abs(r[i] - r7a[("both", "withQ", k)][i]) for i in range(12))))
    pr("")

    # ------------------------------------------------- R7(f)
    pr("=== R7(f) extrapolation, both withQ base ===")
    for k in [2, 1]:
        S = posterior(nmats(mat_add(FzA, FjA), mat_add(NzA, NjA), k, sig1), sig1)
        for g in [0, 1]:
            ia, ie = g * 6, g * 6 + 5
            ic, isd, idp = g * 6 + 2, g * 6 + 3, g * 6 + 4
            for pt in [100.0, 200.0, 500.0, 1000.0]:
                sc = math.sqrt(S[ia][ia] + S[ie][ie] / pt ** 2 - 2.0 * S[ia][ie] / pt)
                cu = (pt / 45.0) * math.sqrt(0.5 * S[ic][ic] + 0.5 * S[isd][isd] + S[idp][idp])
                pr("R7f k=" + str(k) + " G=" + str(g) + " pT=" + fg(pt) + " scale=" + fg(sc) +
                   " curvature=" + fg(cu))
    pr("")

    # ------------------------------------------------- R7(g)
    pr("=== R7(g) FSH1 old-style: only Z, noQ, N_c=weight_cell_range, M=F-2N, no non-neg ===")
    Fg, Ng = ctx.pair("A_Z", 2, 2, override=True)
    M = mat_add(Fg, Ng, -2.0)

    def rd(v):
        return 1.0 / math.sqrt(diag_quad(v, M))

    def vec12(d):
        v = [0.0] * 12
        for i in d:
            v[i] = 1.0
        return v

    da, dk, dc, dc0 = rd(vec12([0, 6])), rd(vec12([1, 7])), rd(vec12([2, 8])), rd(vec12([2]))
    pr("R7g a(a_g0=a_g1=1)=" + fg(da) + " ratio/7.25e-5=" + fg(da / 7.25e-5) + " | kappa=" + fg(dk) +
       " ratio/1.13e-2=" + fg(dk / 1.13e-2) + " | c(c_g0=c_g1=1)=" + fg(dc) + " ratio/1.00e-4=" +
       fg(dc / 1.00e-4) + " | c(c_g0 only)=" + fg(dc0) + " ratio/1.45e-4=" + fg(dc0 / 1.45e-4))
    pr("")

    # ------------------------------------------------- R7(h)
    pr("=== R7(h) predictions ===")
    for k in [2, 1]:
        Sz = posterior(nmats(FzA, NzA, k, sig1), sig1)
        Sb = posterior(nmats(mat_add(FzA, FjA), mat_add(NzA, NjA), k, sig1), sig1)
        s = "R7h P2 k=" + str(k) + " |"
        for g in [0, 1]:
            ic = g * 6 + 2

            def cur(S_):
                return (200.0 / 45.0) * math.sqrt(0.5 * S_[ic][ic] + 0.5 * S_[ic + 1][ic + 1] + S_[ic + 2][ic + 2])

            cb, cz = cur(Sb), cur(Sz)
            rat = cb / cz - 1.0
            s += " G" + str(g) + " both=" + fg(cb) + " Z=" + fg(cz) + " ratio-1=" + fg(rat) + " abs=" + fg(abs(rat), 3) + " |"
        pr(s)
    for k in [2, 1]:
        ev, U, ri = eig_bands(k, 1.0)
        Fb = mat_add(FzA, FjA)
        nd = 0
        for i in range(12):
            v = [U[r][i] for r in range(12)]
            wsum = v[0] ** 2 + v[5] ** 2 + v[6] ** 2 + v[11] ** 2
            if ri[i] > 0.9 and wsum >= 0.5:
                nd += 1
                # M = I + diag(sigma) F_both diag(sigma); v' M^-1 v
                Mi = [[(1.0 if a == b else 0.0) + sig1[a] * Fb[a][b] * sig1[b] for b in range(12)] for a in range(12)]
                Inv = inverse(Mi)
                val = math.sqrt(diag_quad(v, Inv))
                pr("R7h P3 k=" + str(k) + " rho_i=" + fg(ri[i]) + " w(a,eps)=" + fg(wsum) + " v=[" +
                   " ".join(fg(x, 3) for x in v) + "] sqrt(v'(I+SF)^-1 v)=" + fg(val, 5))
        pr("R7h P3 k=" + str(k) + " n directions = " + str(nd))
    for k in [2, 1]:
        Fj, Nj = ctx.pair("A_J", 2, 3, p=3e-4, w=0.05)
        Sz = posterior(nmats(FzA, NzA, k, sig1), sig1)
        Sb = posterior(nmats(mat_add(FzA, Fj), mat_add(NzA, Nj), k, sig1), sig1)
        s = "R7h P4 k=" + str(k) + " |"
        for g in [0, 1]:
            i = g * 6 + 1
            eb, ez = math.sqrt(Sb[i][i]), math.sqrt(Sz[i][i])
            rat = eb / ez - 1.0
            s += " kappa_g" + str(g) + " both=" + fg(eb) + " Z=" + fg(ez) + " ratio-1=" + fg(rat) + " abs=" + fg(abs(rat), 3) + " |"
        pr(s)
    for k in [2, 1]:
        pr("R7h P5 k=" + str(k) + " d_g0 noQ=" + fg(r7a[("both", "noQ", k)][4]) + " withQ=" +
           fg(r7a[("both", "withQ", k)][4]) + " ; d_g1 noQ=" + fg(r7a[("both", "noQ", k)][10]) + " withQ=" +
           fg(r7a[("both", "withQ", k)][10]))
    for k in [2, 1]:
        Sz = posterior(nmats(FzA, NzA, k, sig1), sig1)
        Sb = posterior(nmats(mat_add(FzA, FjA), mat_add(NzA, NjA), k, sig1), sig1)
        ratios = []
        pr("R7h P1 k=" + str(k) + ":")
        gy = ctx.blocks["A_Y"]
        uok = gy.usable(3)
        for c in range(gy.ncell):
            sel = [b for b in range(gy.B) if gy.bin_cell[b] == c and uok[b] and gy.wpos[c]]
            if not sel:
                pr("    cell " + str(gy.cells[c]) + " no usable bin")
                continue
            wsum = sum(gy.weight_bin[b] for b in sel)
            g = []
            for k6 in range(6):
                s = 0.0
                for b in sel:
                    s += gy.weight_bin[b] * gy.jac[b][0][k6]
                g.append(s / wsum)
            for k6 in range(6):
                s = 0.0
                for b in sel:
                    s += gy.weight_bin[b] * gy.jac[b][0][6 + k6]
                g.append(s / wsum)
            eb_ = math.sqrt(max(diag_quad(g, Sb), 0.0))
            ez_ = math.sqrt(max(diag_quad(g, Sz), 0.0))
            ratios.append(ez_ / eb_)
            pr("    cell " + str(gy.cells[c]) + " nbins=" + str(len(sel)) + " errY_both=" + fg(eb_) +
               " errY_Z=" + fg(ez_) + " Z/both=" + fg(ez_ / eb_, 5))
        if ratios:
            si = sorted(ratios)
            med = si[len(si) // 2] if len(si) % 2 else 0.5 * (si[len(si) // 2 - 1] + si[len(si) // 2])
            pr("R7h P1 k=" + str(k) + " median=" + fg(med) + " min=" + fg(si[0]) + " max=" + fg(si[-1]))
    pr("")

    # ================================================================ FSH2
    FjB, NjB = ctx.pair("B_J", 2, 3)

    # ------------------------------------------------- R8(a)
    pr("=== R8(a) FSH2, d_g0/d_g1, 2 groups, prior x1, base floors, J/psi merged ===")
    r8a = {}
    for k in [0, 1, 2]:
        for dat in ["Z", "both"]:
            for zl, zw in [("merged", "Bm"), ("split", "Bs")]:
                for kq, ks in [("withQ", 3), ("noQ", 2)]:
                    Fz, Nz = ctx.pair(zw, 2, ks)
                    Fj, Nj = ctx.pair("B_J", 2, ks)
                    if dat == "Z":
                        Fd, Nd = Fz, Nz
                    else:
                        Fd, Nd = mat_add(Fz, Fj), mat_add(Nz, Nj)
                    Mfr = nmats(Fd, Nd, k, sig1)
                    S = posterior(Mfr, sig1)
                    r = rho_vec(S, sig1)
                    rs = d_rho(Mfr, sig1, "same")
                    ro = d_rho(Mfr, sig1, "opp")
                    r8a[(dat, zl, kq, k)] = (Mfr, r, rs, ro)
                    lab = "R8a " + dat + " Z=" + zl + " " + kq + " k=" + str(k)
                    if k in (1, 2):
                        pr(lab + " rho(d_g0)=" + fg(r[4]) + " rho(d_g1)=" + fg(r[10]) + " rho_same=" + fg(rs) +
                           " rho_opp=" + fg(ro))
                        pr(lab + " err(d_g0)=" + fg(math.sqrt(S[4][4])) + " err(d_g1)=" +
                           fg(math.sqrt(S[10][10])) + " sd(d0-d1)=" +
                           fg(math.sqrt(S[4][4] + S[10][10] - 2 * S[4][10])) + " sd(d0+d1)=" +
                           fg(math.sqrt(S[4][4] + S[10][10] + 2 * S[4][10])))
                    else:
                        pr(lab + " rho(d_g0)=" + fg(r[4]) + " rho(d_g1)=" + fg(r[10]) + " rho_same=" + fg(rs) +
                           " rho_opp=" + fg(ro))
    pr("")

    # ------------------------------------------------- R8(b)
    pr("=== R8(b) Q systematic sigma_Q, FSH2 withQ ===")
    sig14 = sig1 + [sig1[4], sig1[10]]
    for sq in [0.0, 1e-4, 3e-4, 1e-3, 3e-3]:
        for zl, zw in [("merged", "Bm"), ("split", "Bs")]:
            if sq > 0.0:
                blk = ctx.blocks[zw]
                F14 = block_fisher(blk, "Z", ctx.nz, 2, 3, extra=[4, 10])
                N14 = block_noise(blk, "Z", ctx.nz, 2, 3, extra=[4, 10])
            for dat in ["Z", "both"]:
                for k in [2, 1]:
                    if sq > 0.0:
                        add = nmats(FjB, NjB, k, sig1) if dat == "both" else None
                        Mtot = reduce_q(F14, N14, k, sig14, sq, add=add)
                    else:
                        Mtot = r8a[(dat, zl, "withQ", k)][0]
                    S = posterior(Mtot, sig1)
                    r = rho_vec(S, sig1)
                    rs = d_rho(Mtot, sig1, "same")
                    pr("R8b sigQ=" + fg(sq, 4) + " " + dat + " Z=" + zl + " k=" + str(k) + " rho(d_g0)=" +
                       fg(r[4]) + " rho(d_g1)=" + fg(r[10]) + " err(d_g0)=" + fg(math.sqrt(S[4][4])) +
                       " err(d_g1)=" + fg(math.sqrt(S[10][10])) + " rho_same=" + fg(rs))
    pr("")

    # ------------------------------------------------- R8(c)
    pr("=== R8(c) Q baseline in d, FSH2 merged ===")
    blk = ctx.blocks["Bm"]
    uok = blk.usable(3)
    A = zeros(2, 2)
    bv = [0.0, 0.0]
    nb_used = 0
    for b in range(blk.B):
        if not (uok[b] and blk.wpos[blk.bin_cell[b]]):
            continue
        v = blk.cov_pair[b][2][2]
        if not (fin(v) and v > 0.0):
            continue
        u = [blk.jac[b][2][4], blk.jac[b][2][10]]
        q = blk.stats[b][2]
        w_ = blk.weight_bin[b] / v
        for i in range(2):
            for j in range(2):
                A[i][j] += w_ * u[i] * u[j]
            bv[i] += w_ * u[i] * q
        nb_used += 1
    x = solve(A, [[bv[0]], [bv[1]]])
    Ai = inverse(A)
    pr("R8c x(d_g0)=" + fg(x[0][0]) + " x(d_g1)=" + fg(x[1][0]) + " err(d_g0)=" + fg(math.sqrt(Ai[0][0])) +
       " err(d_g1)=" + fg(math.sqrt(Ai[1][1])) + " nbins=" + str(nb_used))
    pr("")

    # ------------------------------------------------- R8(d)
    pr("=== R8(d) FSH2 old-style: merged, N_c=weight_cell_range, M=F-2N, no non-neg ===")
    Fg, Ng = ctx.pair("Bm", 2, 2, override=True)
    M2 = mat_add(Fg, Ng, -2.0)

    def rd2(v):
        return 1.0 / math.sqrt(diag_quad(v, M2))

    da, dk, dc, dc0 = rd2(vec12([0, 6])), rd2(vec12([1, 7])), rd2(vec12([2, 8])), rd2(vec12([2]))
    pr("R8d a(a_g0=a_g1=1)=" + fg(da) + " ratio/7.25e-5=" + fg(da / 7.25e-5) + " | kappa=" + fg(dk) +
       " ratio/1.13e-2=" + fg(dk / 1.13e-2) + " | c(c_g0=c_g1=1)=" + fg(dc) + " ratio/1.00e-4=" +
       fg(dc / 1.00e-4) + " | c(c_g0 only)=" + fg(dc0) + " ratio/1.45e-4=" + fg(dc0 / 1.45e-4))
    pr("")

    # ------------------------------------------------- R8(e)
    pr("=== R8(e) FSH2 both withQ sigQ=0 ===")
    for zl, zw in [("merged", "Bm"), ("split", "Bs")]:
        Fz, Nz = ctx.pair(zw, 2, 3)
        for k in [0, 1, 2]:
            S = posterior(nmats(mat_add(Fz, FjB), mat_add(Nz, NjB), k, sig1), sig1)
            pr("R8e Z=" + zl + " k=" + str(k) + " rho: " + tag(nm, rho_vec(S, sig1)))
            if k == 2:
                pr("R8e Z=" + zl + " k=2 err: " + " ".join(a + "=" + fg(math.sqrt(S[i][i])) for i, a in enumerate(nm)))
    pr("")

    # ------------------------------------------------- R8(f)
    pr("=== R8(f) four-class check, FSH2 split ===")
    blk = ctx.blocks["Bs"]
    uok = blk.usable(3)
    for cls in range(4):
        sel = [b for b in range(blk.B) if b % 4 == cls and uok[b] and blk.wpos[blk.bin_cell[b]]]
        m0 = median([blk.jac[b][2][4] * 45.0 for b in sel])
        m1 = median([blk.jac[b][2][10] * 45.0 for b in sel])
        sw = sum(blk.weight_bin[b] for b in sel)
        pr("R8f class " + str(cls) + " nbins=" + str(len(sel)) + " median(dQ/dd_g0*45)=" + fg(m0) +
           " median(dQ/dd_g1*45)=" + fg(m1) + " sum(weight_bin)=" + fg(sw))
    pr("")

    # ------------------------------------------------- R8(g)
    pr("=== R8(g) FSH1 vs FSH2 (2 groups, withQ, base, k=2) ===")
    f1z = rho_vec(posterior(nmats(FzA, NzA, 2, sig1), sig1), sig1)
    f1b = rho_vec(posterior(nmats(mat_add(FzA, FjA), mat_add(NzA, NjA), 2, sig1), sig1), sig1)
    FzB, NzB = ctx.pair("Bm", 2, 3)
    f2z = rho_vec(posterior(nmats(FzB, NzB, 2, sig1), sig1), sig1)
    f2b = rho_vec(posterior(nmats(mat_add(FzB, FjB), mat_add(NzB, NjB), 2, sig1), sig1), sig1)
    for lab, a, b in [("Z", f1z, f2z), ("both", f1b, f2b)]:
        pr("R8g " + lab + ":")
        for i, a_ in enumerate(nm):
            pr("    " + a_ + " FSH1=" + fg(a[i]) + " FSH2=" + fg(b[i]) + " FSH1-FSH2=" + fg(a[i] - b[i]) +
               " band " + band(a[i]) + "/" + band(b[i]))
        pr("R8g " + lab + " max|diff| = " + fg(max(abs(a[i] - b[i]) for i in range(12))))
        ch = [nm[i] for i in range(12) if band(a[i]) != band(b[i])]
        pr("R8g " + lab + " band differ: " + (", ".join(ch) if ch else "none"))
    pr("")


def median(v):
    if not v:
        return float("nan")
    s = sorted(v)
    n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


if __name__ == "__main__":
    main()
