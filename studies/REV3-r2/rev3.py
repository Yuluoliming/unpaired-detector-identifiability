import json
import sys
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")

ROOT = r"C:\Users\AhrixMarin\Desktop\otus_program"


def load(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


NZ = load(ROOT + r"\_audit\FND5p\S2_z.json")
NJ = load(ROOT + r"\_audit\FND5p\S3_jpsi.json")


class Block:
    def __init__(self, path, kind, std="merged"):
        d = load(path)
        self.res = d["res"]
        self.cells = list(d["cells"])
        self.wcr = np.array(d["weight_cell_range"], float)
        src = d if kind == "fsh1" else d["bins"][std]
        self.wb = np.array(src["weight_bin"], float)
        self.stats = np.array(src["stats"], float)
        self.cov = np.array(src["cov_pair"], float)
        self.jac = np.array(src["jac"], float)
        self.jdev = np.array(src["jac_dev"], float)
        self.per = self.wb.size // len(self.cells)
        self.ncell = len(self.cells)
        self._fill_flat()

    def _fill_flat(self):
        n = self.ncell * self.per
        self.jdev_flat = np.asarray(self.jdev, float).reshape(16, n, 3, 24)

    def data_counts(self, which):
        out = []
        for c in self.cells:
            if self.res == "Z":
                out.append(float(NZ["data"]["cell_class_counts"][str(c)][which]))
            else:
                out.append(float(NJ["central"][str(c)][which]["sig"]))
        return np.array(out)

    def bs(self, which):
        out = []
        for c in self.cells:
            out.append(float(NJ["central"][str(c)][which]["bs"]))
        return np.array(out)


A_Z = Block(ROOT + r"\studies\FSH1\S2_Z.json", "fsh1")
A_J = Block(ROOT + r"\studies\FSH1\S2_J.json", "fsh1")
A_Y = Block(ROOT + r"\studies\FSH1\S2_Y.json", "fsh1")
B_Z = Block(ROOT + r"\studies\FSH2\S2_Z.json", "fsh2", "merged")
B_Zs = Block(ROOT + r"\studies\FSH2\S2_Z.json", "fsh2", "split")
B_J = Block(ROOT + r"\studies\FSH2\S2_J.json", "fsh2", "merged")

PNAMES = ["a", "kappa", "c", "s", "d", "eps"]
PRI4 = {"a": 2e-3, "kappa": 0.15,
        "c": [2e-3, 2e-3, 8e-3, 8e-3],
        "s": [2e-3, 2e-3, 8e-3, 8e-3],
        "d": [2e-3, 2e-3, 8e-3, 8e-3],
        "eps": 3e-3}


def priors(ngroup):
    v = []
    for g in range(ngroup):
        for k in range(6):
            p = PNAMES[k]
            val = PRI4[p]
            v.append(float(val[g]) if isinstance(val, list) else float(val))
    return np.array(v)


def merge(M, ngroup):
    if ngroup == 4:
        return np.array(M, float)
    M = np.asarray(M, float)
    if M.shape[-1] == 12:
        return M
    a = M.reshape(M.shape[:-1] + (2, 12))
    return a[..., 0, :] + a[..., 1, :]


def binned_index(sl, blk):
    jd = np.asarray(blk.jdev, float).reshape(-1, 12, 3, 24)
    ld = np.empty(int(np.sum([(s.stop - s.start) for s in sl])), int)
    for s in sl:
        ld[s.start - sl[0].start:s.stop - sl[0].start] = np.arange(s.start, s.stop)
    return jd[:, ld]


def block_FN(blk, which, ngroup, use_q, p_floor, w_floor, no_bins=False, extra_d=False):
    N = blk.data_counts(which)
    bsarr = blk.bs(which) if blk.res == "J" else np.zeros(blk.ncell)
    K = 3 if use_q else 2
    covlo = np.asarray(blk.cov, float).reshape(-1, 3, 3)
    jaclo = np.asarray(blk.jac, float).reshape(-1, 3, 24)
    devlo = np.asarray(blk.jdev, float).reshape(-1, blk.per, 3, 24)
    Jall = merge(jaclo, ngroup)
    Devall = None
    nglob = Jall.shape[0]
    if extra_d:
        npar = 14
    else:
        npar = Jall.shape[-1]

    base_n = Jall.shape[-1]

    def addx(A):
        X = np.zeros(A.shape[:-1] + (npar,))
        X[..., :base_n] = A[..., :base_n]
        if extra_d:
            X[..., 2, 12] = A[..., 2, 4]
            X[..., 2, 13] = A[..., 2, 10]
        return X

    if extra_d:
        Jall = addx(Jall)
        pass
    F = np.zeros((npar, npar))
    Nmat = np.zeros((npar, npar))
    diag = []
    for ci in range(blk.ncell):
        wc = blk.wcr[ci]
        if not (wc > 0):
            diag.append((blk.cells[ci], 0, float(wc), 0.0))
            continue
        sl = slice(ci * blk.per, (ci + 1) * blk.per)
        wb = blk.wb[sl]
        if no_bins:
            nb = np.full(blk.per, wc)
        else:
            nb = N[ci] * wb / wc
        g = sl.start // blk.per
        jdev_sl = np.asarray(blk.jdev_flat[:, g], float)
        nrow = jdev_sl.shape[0]
        cov2 = covlo[sl]
        jac2 = jaclo[sl]
        okc = (np.all(np.isfinite(cov2), axis=(1, 2))
               & np.all(np.isfinite(jac2), axis=(1, 2)))
        okd = np.all(np.isfinite(jdev_sl), axis=tuple(range(1, jdev_sl.ndim)))
        if jdev_sl.shape[0] == 16 and blk.per != 16:
            okd = np.array([np.all(okd) for _ in range(blk.per)])
        elif okd.size == 1:
            okd = np.repeat(okd, blk.per)
        okd = np.asarray(okd).reshape(-1)
        if okd.size != blk.per:
            okd = np.repeat(bool(np.all(okd)), blk.per)
        ok = (nb >= 100) & okc & okd
        idx = np.where(ok)[0]
        if idx.size == 0:
            diag.append((blk.cells[ci], 0, float(wc), float(bsarr[ci])))
            continue
        b = sl.start + idx
        covs = cov2[idx]
        Ja = Jall[sl.start:sl.stop][idx]
        jd3 = np.asarray(blk.jdev, float).reshape(16, blk.ncell * blk.per, 3, 24)[:, sl]
        Dl = merge(jd3, ngroup)
        Dl = Dl.reshape(16, blk.per, Dl.shape[-2], Dl.shape[-1])
        if extra_d:
            Dl = np.stack([addx(Dl[t]) for t in range(16)])
        Da = Dl[:, idx]
        nbu = nb[idx]
        nuse = b.size
        infl = (1.0 + 2.0 * bsarr[ci]) if blk.res == "J" else 1.0
        V = np.zeros((nuse * K, nuse * K))
        covs = covs[:, :K, :K]
        for i in range(nuse):
            V[i * K:(i + 1) * K, i * K:(i + 1) * K] = infl * covs[i] / nbu[i]
        pf, wf = (p_floor, w_floor) if blk.res == "J" else (0.0, 0.0)
        if pf > 0:
            for i in range(nuse):
                for j in range(nuse):
                    V[i * K + 0, j * K + 0] += (pf * 3.0969) ** 2
        if wf > 0:
            sd = np.asarray(blk.stats, float).reshape(-1, blk.per, 3)[g][idx][:, 1]
            for i in range(nuse):
                for j in range(nuse):
                    V[i * K + 1, j * K + 1] += wf ** 2 * sd[i] * sd[j]
        Vinv = np.linalg.inv(V)
        Ji = Ja[:, :K, :].transpose(0, 2, 1).reshape(nuse * K, npar)
        F += Ji.T @ Vinv @ Ji
        for t in range(16):
            Dm3 = Da[t][:, :K, :]
            Di = Dm3.transpose(0, 2, 1).reshape(nuse * K, npar)
            ti = Di.T @ Vinv @ Di
            Nmat += ti
            if t == 0:
                loctr = np.trace(ti)
        diag.append((blk.cells[ci], nuse, float(wc), float(bsarr[ci])))
    Nmat *= 15.0 / 16.0
    return F, Nmat, diag


def nonneg(M, sig):
    d = 1.0 / sig
    Mt = (M * d[:, None]) * d[None, :]
    Mt = 0.5 * (Mt + Mt.T)
    ev, evec = np.linalg.eigh(Mt)
    ev = np.clip(ev, 0.0, None)
    Mt = evec @ np.diag(ev) @ evec.T
    return (Mt * sig[:, None]) * sig[None, :]


def combined(parts, sig, k, floor_neg=True):
    Ftot = np.zeros((sig.size, sig.size))
    for F, Nm in parts:
        if floor_neg:
            Ftot = Ftot + nonneg(F - k * Nm, sig)
        else:
            Ftot = Ftot + (F - k * Nm)
    return Ftot


def readout(Ftot, sig):
    S = np.linalg.inv(Ftot + np.diag(1.0 / sig ** 2))
    dp = np.diag(S)
    rho = np.sqrt(dp) / sig
    return S, rho, np.sqrt(dp)


def tier(r):
    if r < 0.5:
        return "data"
    if r > 0.9:
        return "prior"
    return "partial"


def f4(x):
    return ("{:.4f}".format(x)) if np.isfinite(x) else "nan"


K12 = ["a_g0", "kappa_g0", "c_g0", "s_g0", "d_g0", "eps_g0",
       "a_g1", "kappa_g1", "c_g1", "s_g1", "d_g1", "eps_g1"]
K24 = [PNAMES[k] + "_g" + str(g) for g in range(4) for k in range(6)]

P0 = 3e-4
W0 = 0.03
sig2 = priors(2)

out = []


def P(s=""):
    print(s)
    out.append(s)


def pvec(v, names):
    return " ".join(names[i] + "=" + f4(v[i]) + "(" + tier(v[i]) + ")" for i in range(len(names)))


# ------------------------------------------------------------------ self checks
P("== 自查（任务书第 6 条）==")
Fz0, Nz0, _ = block_FN(A_Z, "N2", 2, True, 0, 0)
P("自查(一) FSH1 A-Z、只用Z、含Q、k=0：kappa_g0 的 rho = " + f4(readout(Fz0, sig2)[1][1]))
Jg = merge(A_Z.jac, 2)
Dg = merge(A_Z.jdev, 2)
N_self = np.zeros((12, 12))
item_traces = np.zeros(16)
for ci in range(A_Z.ncell):
    wc = A_Z.wcr[ci]
    if not (wc > 0):
        continue
    sl = slice(ci * A_Z.per, (ci + 1) * A_Z.per)
    nb = A_Z.data_counts("N2")[ci] * A_Z.wb[sl] / wc
    cov2 = A_Z.cov.reshape(-1, 3, 3)
    jac2 = A_Z.jac.reshape(-1, 3, 24)
    dev2 = np.asarray(A_Z.jdev, float).reshape(16, -1, 3, 24)
    ok = ((nb >= 100) & np.all(np.isfinite(cov2[sl]), axis=(1, 2))
          & np.all(np.isfinite(jac2[sl]), axis=(1, 2))
          & np.all(np.isfinite(dev2[:, sl]), axis=(0, 2, 3)))
    idx = np.where(ok)[0]
    if idx.size == 0:
        continue
    b = sl.start + idx
    nu = b.size
    V = np.zeros((nu * 3, nu * 3))
    for i in range(nu):
        V[i * 3:(i + 1) * 3, i * 3:(i + 1) * 3] = cov2[b[i]][:3, :3] / nb[idx][i]
    Vi = np.linalg.inv(V)
    for t in range(16):
        Dm = Dg[t][b][:, :3, :].transpose(0, 2, 1).reshape(nu * 3, 12)
        item_traces[t] += np.trace(Dm.T @ Vi @ Dm)
P("自查(二) A-Z 只用Z 含Q：tr(15/16*Σ_i D_i V^-1 D_i) = " + "{:.4e}".format(15.0 / 16.0 * item_traces.sum()) +
  " ；单项迹最大 = " + "{:.4e}".format(item_traces.max()) + " ；单项迹最小 = " + "{:.4e}".format(item_traces.min()) +
  " ；比值(总和/最大单项) = " + "{:.2f}".format(15.0 / 16.0 * item_traces.sum() / item_traces.max()))

# ------------------------------------------------------------------ caches
cZ = {}
cJ = {}


def Zblk(tag, std="merged"):
    return A_Z if tag == "F1" else (B_Z if std == "merged" else B_Zs)


def getZ(tag, ng, use_q, std="merged"):
    key = (tag, ng, use_q, std)
    if key not in cZ:
        cZ[key] = block_FN(Zblk(tag, std), "N2", ng, use_q, 0, 0)
    return cZ[key]


def getJ(tag, ng, use_q, pf, wf, col):
    key = (tag, ng, use_q, pf, wf, col)
    if key not in cJ:
        cJ[key] = block_FN(A_J if tag == "F1" else B_J, col, ng, use_q, pf, wf)
    return cJ[key]


def scenario(tag, ng, use_q, ks, pf=P0, wf=W0, col="N2", std="merged", prf=1.0):
    sig = priors(ng) * prf
    Z = getZ(tag, ng, use_q, std)
    J = getJ(tag, ng, use_q, pf, wf, col)
    res = {}
    for model in ["Z", "J", "ZJ"]:
        parts = []
        if model in ("Z", "ZJ"):
            parts.append(Z[:2])
        if model in ("J", "ZJ"):
            parts.append(J[:2])
        for k in ks:
            Ftot = combined(parts, sig, k)
            S, rho, err = readout(Ftot, sig)
            res[(model, k)] = (Ftot, S, rho, err)
    return res, sig


# ------------------------------------------------------------------ R7 a
P("")
P("==== R7 (a) FSH1 基准（两组、基准地板、先验x1）====")
RA = {}
for use_q in [True, False]:
    res, sig = scenario("F1", 2, use_q, [2, 1, 0])
    RA[use_q] = res
    for model in ["Z", "J", "ZJ"]:
        lab = {"Z": "只用Z", "J": "只用Jpsi", "ZJ": "两者"}[model]
        for k in [2, 1, 0]:
            rho = res[(model, k)][2]
            P("R7a 含Q=" + str(use_q) + " " + lab + " k=" + str(k) + " rho | " + pvec(rho, K12))
        err = res[(model, 2)][3]
        P("R7a 含Q=" + str(use_q) + " " + lab + " k=2 后验误差 | " + " ".join(K12[i] + "=" + "{:.4e}".format(err[i]) for i in range(12)))

# ------------------------------------------------------------------ R7 b
P("")
P("==== R7 (b) FSH1 四组、含Q、基准地板、先验x1：两者 24 个参数 ====")
res4, sig4 = scenario("F1", 4, True, [2, 0])
for k in [2, 0]:
    P("R7b 四组含Q 两者 k=" + str(k) + " rho | " + pvec(res4[("ZJ", k)][2], K24))
    P("R7b 四组含Q 只用Z k=" + str(k) + " rho | " + pvec(res4[("Z", k)][2], K24))
    P("R7b 四组含Q 只用Jpsi k=" + str(k) + " rho | " + pvec(res4[("J", k)][2], K24))

# ------------------------------------------------------------------ R7 c
P("")
P("==== R7 (c) FSH1 地板扫描（两者、含Q、先验x1，两组）====")
ids_c = [("a_g0", 0), ("eps_g0", 5), ("kappa_g0", 1), ("a_g1", 6), ("eps_g1", 11), ("kappa_g1", 7)]
for pf in [0.0, 1e-4, 3e-4, 1e-3]:
    for wf in [0.0, 0.01, 0.03, 0.05, 0.10]:
        res, _ = scenario("F1", 2, True, [2], pf=pf, wf=wf)
        rho = res[("ZJ", 2)][2]
        P("R7c p=" + "{:.0e}".format(pf) + " w=" + "{:.2f}".format(wf) + " rho | " +
          " ".join(nm + "=" + f4(rho[i]) for nm, i in ids_c))

# ------------------------------------------------------------------ R7 d
P("")
P("==== R7 (d) 先验倍数的本征方向计数（两者、含Q、基准地板）====")
for f in [0.5, 1.0, 2.0]:
    res, sig = scenario("F1", 2, True, [2], prf=f)
    Ftot = res[("ZJ", 2)][0]
    Mt = (Ftot * sig[:, None]) * sig[None, :]
    lam = np.linalg.eigvalsh(0.5 * (Mt + Mt.T))
    ri = 1.0 / np.sqrt(1.0 + lam)
    P("R7d 先验x" + str(f) + " 本征方向：data(rho<0.5)=" + str(int(np.sum(ri < 0.5))) +
      " prior(rho>0.9)=" + str(int(np.sum(ri > 0.9))) + " partial=" + str(int(np.sum((ri >= 0.5) & (ri <= 0.9)))) +
      " | rho_i = " + " ".join("{:.4f}".format(x) for x in ri))

# ------------------------------------------------------------------ R7 e
P("")
P("==== R7 (e) J/psi 全部事例（两者、含Q、基准地板）====")
resAll, _ = scenario("F1", 2, True, [2], col="all")
rhoAll = resAll[("ZJ", 2)][2]
rhoN2 = RA[True][("ZJ", 2)][2]
P("R7e 全部事例 两者 k=2 rho | " + pvec(rhoAll, K12))
d = np.abs(rhoAll - rhoN2)
imax = int(np.argmax(d))
P("R7e 与恰好两个mu相比 rho 的最大变化 = " + "{:.4f}".format(d[imax]) + "（" + K12[imax] + "：" + f4(rhoN2[imax]) + " -> " + f4(rhoAll[imax]) + "）")
P("R7e 只用Jpsi全部事例 两者 后验误差 k=2 | " + " ".join(K12[i] + "=" + "{:.4e}".format(resAll[("ZJ", 2)][3][i]) for i in range(12)))

# ------------------------------------------------------------------ R7 f
P("")
P("==== R7 (f) 外推（两者、含Q、基准，两组）====")
S_f = RA[True][("ZJ", 2)][1]
P("R7f G=0 a 误差=" + "{:.4e}".format(np.sqrt(S_f[0, 0])) + " eps 误差=" + "{:.4e}".format(np.sqrt(S_f[5, 5])) +
  " G=1 a 误差=" + "{:.4e}".format(np.sqrt(S_f[6, 6])) + " eps 误差=" + "{:.4e}".format(np.sqrt(S_f[11, 11])))
for g in range(2):
    ia, ic, isx, idp, ie = 6 * g + 0, 6 * g + 2, 6 * g + 3, 6 * g + 4, 6 * g + 5
    for pt in [100.0, 200.0, 500.0, 1000.0]:
        esc = np.sqrt(S_f[ia, ia] + S_f[ie, ie] / pt ** 2 - 2 * S_f[ia, ie] / pt)
        cur = (pt / 45.0) * np.sqrt(0.5 * S_f[ic, ic] + 0.5 * S_f[isx, isx] + S_f[idp, idp])
        P("R7f G=" + str(g) + " pT=" + "{:.0f}".format(pt) + " 标度误差=" + "{:.4e}".format(esc) + " 曲率项误差=" + "{:.4e}".format(cur))
cur200 = {}
for g in range(2):
    ic, isx, idp = 6 * g + 2, 6 * g + 3, 6 * g + 4
    cur200[g] = (200.0 / 45.0) * np.sqrt(0.5 * S_f[ic, ic] + 0.5 * S_f[isx, isx] + S_f[idp, idp])

# ------------------------------------------------------------------ R7 g
P("")
P("==== R7 (g) 与旧结果对照（只用Z、不含Q、N_c=weight_cell_range、M=F-2N、不做非负化）====")


def old_check(blk, tag):
    FA = np.zeros((12, 12))
    NA = np.zeros((12, 12))
    for ci in range(blk.ncell):
        wc = blk.wcr[ci]
        if not (wc > 0):
            continue
        sl = slice(ci * blk.per, (ci + 1) * blk.per)
        nb = blk.wb[sl]
        covb = np.asarray(blk.cov, float).reshape(-1, 3, 3)[sl]
        jacb = np.asarray(blk.jac, float).reshape(-1, 3, 24)[sl]
        devb = np.asarray(blk.jdev, float).reshape(16, blk.ncell * blk.per, 3, 24)[:, sl]
        ok = ((nb >= 100) & np.all(np.isfinite(covb), axis=(1, 2))
              & np.all(np.isfinite(jacb), axis=(1, 2))
              & np.all(np.isfinite(devb), axis=(0, 2, 3)))
        idx = np.where(ok)[0]
        if idx.size == 0:
            continue
        b = sl.start + idx
        nu = b.size
        V = np.zeros((nu * 2, nu * 2))
        for i in range(nu):
            V[i * 2:(i + 1) * 2, i * 2:(i + 1) * 2] = covb[idx][i][:2, :2] / nb[idx][i]
        Vi = np.linalg.inv(V)
        Jm = merge(jacb[idx], 2)[:, :2, :].transpose(0, 2, 1).reshape(nu * 2, 12)
        FA += Jm.T @ Vi @ Jm
        Dm_all = merge(devb[:, idx], 2)
        for t in range(16):
            Dm = Dm_all[t][:, :2, :].transpose(0, 2, 1).reshape(nu * 2, 12)
            NA += Dm.T @ Vi @ Dm
    M2 = FA - 2.0 * (15.0 / 16.0) * NA
    refs = {"a_g0+g1（都是1）": (([0, 6], 7.25e-5)),
            "kappa_g0+g1（都是1）": (([1, 7], 1.13e-2)),
            "c_g0+c_g1（都是1）": (([2, 8], 1.00e-4)),
            "只有c_g0 是1": (([2], 1.45e-4))}
    vals = {}
    for nm, (idxs, ref) in refs.items():
        v = np.zeros(12)
        v[idxs] = 1.0
        q = v @ M2 @ v
        if q <= 0:
            P(tag + " 方向 " + nm + " ：v'Mv = " + "{:.4e}".format(q) + "（<=0，开方无定义）")
            vals[nm] = float("nan")
            continue
        s = 1.0 / np.sqrt(q)
        vals[nm] = s
        P(tag + " 方向 " + nm + " | 1/sqrt(v'Mv) = " + "{:.6e}".format(s) + " 除以参考 " + "{:.2e}".format(ref) + " = " + "{:.3f}".format(s / ref))
    return M2, vals


M_A, vals_A = old_check(A_Z, "R7g")
M_B, vals_B = old_check(B_Z, "R8d")

# ------------------------------------------------------------------ R7 h
P("")
P("==== R7 (h) 预测的读数 P1..P5 ====")
for k in [2, 1]:
    res = RA[True]
    SZJ = res[("ZJ", k)][1]
    SZ = res[("Z", k)][1]
    for g in range(2):
        ic, isx, idp = 6 * g + 2, 6 * g + 3, 6 * g + 4
        cj = (200.0 / 45.0) * np.sqrt(0.5 * SZJ[ic, ic] + 0.5 * SZJ[isx, isx] + SZJ[idp, idp])
        cz = (200.0 / 45.0) * np.sqrt(0.5 * SZ[ic, ic] + 0.5 * SZ[isx, isx] + SZ[idp, idp])
        P("P2 k=" + str(k) + " G=" + str(g) + " pT=200 曲率项误差 两者=" + "{:.4e}".format(cj) + " 只用Z=" + "{:.4e}".format(cz) +
          " |两者/只用Z-1| = " + "{:.4f}".format(abs(cj / cz - 1.0)))
for k in [2, 1]:
    res = RA[True]
    sig = sig2
    FZ = res[("Z", k)][0]
    Mt = (FZ * sig[:, None]) * sig[None, :]
    lam, evec = np.linalg.eigh(0.5 * (Mt + Mt.T))
    ri = 1.0 / np.sqrt(1.0 + lam)
    FZJ = res[("ZJ", k)][0]
    IP = np.eye(12) + (FZJ * sig[:, None]) * sig[None, :]
    IPi = np.linalg.inv(IP)
    aeps = [0, 5, 6, 11]
    P("P3 k=" + str(k) + " 只用Z rho_i = " + " ".join("{:.4f}".format(x) for x in ri))
    hit = False
    for i in range(12):
        v = evec[:, i]
        frac = float(np.sum(v[aeps] ** 2))
        if ri[i] > 0.9 and frac >= 0.5:
            hit = True
            val = np.sqrt(float(v @ IPi @ v))
            P("P3 k=" + str(k) + " 方向 i=" + str(i) + " rho_i=" + "{:.4f}".format(ri[i]) + " a+eps 平方和=" + "{:.4f}".format(frac) +
              " 两者时 sqrt(v'(I+sig F sig)^-1 v)=" + "{:.4f}".format(val) +
              " 后验标准差(把该方向当参数)=" + "{:.4f}".format(np.sqrt(float(v @ res[("ZJ", k)][1] @ v))))
    if not hit:
        P("P3 k=" + str(k) + " 没有满足 rho_i>0.9 且 a+eps 平方和>=0.5 的本征方向")
for k in [2, 1]:
    resW, _ = scenario("F1", 2, True, [k], wf=0.05)
    SZJw = resW[("ZJ", k)][1]
    SZw = resW[("Z", k)][1]
    for g in range(2):
        ik = 6 * g + 1
        e1 = np.sqrt(SZJw[ik, ik])
        e0 = np.sqrt(SZw[ik, ik])
        P("P4 k=" + str(k) + " G=" + str(g) + " kappa 后验误差（宽度地板 0.05）两者=" + "{:.4e}".format(e1) + " 只用Z=" + "{:.4e}".format(e0) +
          " |两者/只用Z-1|=" + "{:.4f}".format(abs(e1 / e0 - 1.0)) +
          " ；基准地板时 两者=" + "{:.4e}".format(np.sqrt(RA[True][("ZJ", k)][1][ik, ik])) + " 只用Z=" + "{:.4e}".format(np.sqrt(RA[True][("Z", k)][1][ik, ik])))
for k in [2, 1]:
    rQ = RA[True][("ZJ", k)][2]
    rN = RA[False][("ZJ", k)][2]
    P("P5 k=" + str(k) + " 两者 d_g0 rho 含Q=" + f4(rQ[4]) + " 不含Q=" + f4(rN[4]) + " 差=" + "{:.4f}".format(rQ[4] - rN[4]) +
      " ；d_g1 rho 含Q=" + f4(rQ[10]) + " 不含Q=" + f4(rN[10]) + " 差=" + "{:.4f}".format(rQ[10] - rN[10]))
for k in [2, 1]:
    SZ = RA[True][("Z", k)][1]
    SZJ = RA[True][("ZJ", k)][1]
    ratios = []
    for ci in range(A_Y.ncell):
        sl = slice(ci * A_Y.per, (ci + 1) * A_Y.per)
        wb = A_Y.wb[sl]
        gsum = np.zeros(12)
        wsum = 0.0
        for li in range(A_Y.per):
            jv = A_Y.jac[sl.start + li][0]
            if not np.all(np.isfinite(jv)) or not (wb[li] > 0):
                continue
            gsum += wb[li] * merge(jv, 2)
            wsum += wb[li]
        gg = gsum / wsum
        ez = np.sqrt(float(gg @ SZ @ gg))
        ezj = np.sqrt(float(gg @ SZJ @ gg))
        ratios.append(ez / ezj)
        P("P1 k=" + str(k) + " 区域=" + str(A_Y.cells[ci]) + " Y 峰位误差 只用Z=" + "{:.4e}".format(ez) + " 两者=" + "{:.4e}".format(ezj) +
          " 只用Z/两者=" + "{:.4f}".format(ez / ezj))
    P("P1 k=" + str(k) + " 比值列表 = " + " ".join("{:.4f}".format(r) for r in ratios) + " ；中位数=" + "{:.4f}".format(float(np.median(ratios))))
P("P1 辅助：两者 k=2 a_g0 rho=" + f4(RA[True][("ZJ", 2)][2][0]) + " a_g1 rho=" + f4(RA[True][("ZJ", 2)][2][6]))

# ------------------------------------------------------------------ R8
P("")
P("==== R8 FSH2（两组、J/psi 用 merged、先验x1、基准地板；除非另有说明）====")
DID = [4, 10]
OID = [i for i in range(12) if i not in DID]
esym = np.array([1.0, 1.0]) / np.sqrt(2.0)
eanti = np.array([1.0, -1.0]) / np.sqrt(2.0)


def dir_rho(Ftot, sig, e):
    FDD = Ftot[np.ix_(DID, DID)]
    FDO = Ftot[np.ix_(DID, OID)]
    FOD = Ftot[np.ix_(OID, DID)]
    FOO = Ftot[np.ix_(OID, OID)]
    Sm = FDD - FDO @ np.linalg.inv(FOO + np.diag(1.0 / sig[OID] ** 2)) @ FOD
    I = max(float(e @ Sm @ e), 0.0)
    Pr = float(e[0] ** 2 / sig[DID[0]] ** 2 + e[1] ** 2 / sig[DID[1]] ** 2)
    return np.sqrt(Pr / (Pr + I))


R8E = {}
P("")
P("R8 (a)：数据 x Z分格 x 含Q —— d_g0、d_g1 的 rho 与后验误差、d0-d1 与 d0+d1 的后验标准差、同向/反向 rho")
for std in ["merged", "split"]:
    for use_q in [True, False]:
        res, sig = scenario("F2", 2, use_q, [2, 1, 0], std=std)
        for model in ["Z", "J", "ZJ"]:
            lab = {"Z": "只用Z", "J": "只用Jpsi(merged)", "ZJ": "两者"}[model]
            R8E[(std, use_q, model)] = res
            S2, rho2, err2 = res[(model, 2)][1:]
            S1, rho1, err1 = res[(model, 1)][1:]
            sd_dif = np.sqrt(S2[4, 4] + S2[10, 10] - 2 * S2[4, 10])
            sd_sum = np.sqrt(S2[4, 4] + S2[10, 10] + 2 * S2[4, 10])
            sy = [dir_rho(res[(model, k)][0], sig, esym) for k in (2, 1, 0)]
            an = [dir_rho(res[(model, k)][0], sig, eanti) for k in (2, 1, 0)]
            P("R8a 含Q=" + str(use_q) + " Z分格=" + std + " " + lab +
              " | d_g0 rho k=2 " + f4(rho2[4]) + "(k=1 " + f4(rho1[4]) + ")" +
              " d_g1 rho k=2 " + f4(rho2[10]) + "(k=1 " + f4(rho1[10]) + ")" +
              " | 误差 d_g0 k=2 " + "{:.4e}".format(err2[4]) + "(k=1 " + "{:.4e}".format(err1[4]) + ")" +
              " d_g1 k=2 " + "{:.4e}".format(err2[10]) + "(k=1 " + "{:.4e}".format(err1[10]) + ")" +
              " | sd(d_g0-d_g1)=" + "{:.4e}".format(sd_dif) + " sd(d_g0+d_g1)=" + "{:.4e}".format(sd_sum) +
              " | 同向 rho k=2 " + f4(sy[0]) + " k=1 " + f4(sy[1]) + " k=0 " + f4(sy[2]) +
              " | 反向 rho k=2 " + f4(an[0]) + " k=1 " + f4(an[1]) + " k=0 " + f4(an[2]))

P("")
P("R8 (b)：电荷量系统误差 sigma_Q（含Q；k=2、1 报 rho 与误差，k=0 报同向 rho）")
sigQ_vals = [0.0, 1e-4, 3e-4, 1e-3, 3e-3]
F14cache = {}
for std in ["merged", "split"]:
    F14cache[std] = block_FN(Zblk("F2", std), "N2", 2, True, 0, 0, extra_d=True)
for sigQ in sigQ_vals:
    for std in ["merged", "split"]:
        F14, N14, _ = F14cache[std]
        Fj = getJ("F2", 2, True, P0, W0, "N2")
        sig14 = np.concatenate([sig2, np.array([sig2[4], sig2[10]])])
        for model in ["Z", "ZJ"]:
            lab = {"Z": "只用Z", "ZJ": "两者"}[model]
            for k in [2, 1, 0]:
                if sigQ > 0:
                    Mn = nonneg(F14 - k * N14, sig14)
                    Mn[12, 12] += 1.0 / sigQ ** 2
                    Mn[13, 13] += 1.0 / sigQ ** 2
                    A_ = Mn[:12, :12]
                    B_ = Mn[:12, 12:]
                    C_ = Mn[12:, 12:]
                    Zred = A_ - B_ @ np.linalg.inv(C_) @ B_.T
                else:
                    Zred = nonneg(F14[:12, :12] - k * N14[:12, :12], sig2)
                if model == "Z":
                    Ftot = Zred
                else:
                    Ftot = Zred + combined([Fj[:2]], sig2, k)
                S, rho, err = readout(Ftot, sig2)
                sy = dir_rho(Ftot, sig2, esym)
                if k == 0:
                    P("R8b sigma_Q=" + "{:.0e}".format(sigQ) + " Z分格=" + std + " " + lab + " k=0 同向 rho=" + f4(sy))
                else:
                    P("R8b sigma_Q=" + "{:.0e}".format(sigQ) + " Z分格=" + std + " " + lab + " k=" + str(k) +
                      " | d_g0 rho=" + f4(rho[4]) + " d_g1 rho=" + f4(rho[10]) +
                      " | 误差 d_g0=" + "{:.4e}".format(err[4]) + " d_g1=" + "{:.4e}".format(err[10]) +
                      " | 同向 rho=" + f4(sy))

P("")
P("R8 (c)：模拟里电荷量基线折算成 d（B-Z merged）")
Jm = merge(B_Z.jac, 2)
UtWU = np.zeros((2, 2))
rhs = np.zeros(2)
nused = 0
ws = []
for b in range(B_Z.wb.size):
    u = np.array([Jm[b][2, 4], Jm[b][2, 10]])
    q = B_Z.stats[b][2]
    vb = B_Z.cov[b][2, 2]
    wb = B_Z.wb[b]
    if not (np.all(np.isfinite(u)) and np.isfinite(q) and np.isfinite(vb) and np.isfinite(wb) and vb > 0 and wb > 0):
        continue
    w = wb / vb
    UtWU += w * np.outer(u, u)
    rhs += w * u * q
    nused += 1
xx = np.linalg.solve(UtWU, rhs)
xe = np.sqrt(np.diag(np.linalg.inv(UtWU)))
P("R8c 格数=" + str(nused) + " | x_d_g0=" + "{:.6e}".format(xx[0]) + " x_d_g1=" + "{:.6e}".format(xx[1]) +
  " | sqrt(diag((UtWU)^-1))=" + "{:.6e}".format(xe[0]) + " " + "{:.6e}".format(xe[1]))
P("R8c x/先验 2e-3：" + "{:.3f}".format(xx[0] / 2e-3) + " " + "{:.3f}".format(xx[1] / 2e-3))

P("")
P("R8 (d)：与旧结果对照 —— 见上 R8d 若干行（B-Z merged、不含Q、M=F-2N、不做非负化）")

P("")
P("R8 (e)：两者、merged、含Q、sigma_Q=0 —— 十二个参数的 rho（k=0、1、2）与后验误差；split 同")
R8E_main = {}
for std in ["merged", "split"]:
    res, sig = scenario("F2", 2, True, [0, 1, 2], std=std)
    for k in [0, 1, 2]:
        S, rho, err = res[("ZJ", k)][1:]
        R8E_main[(std, k)] = (S, rho, err)
        P("R8e Z分格=" + std + " k=" + str(k) + " rho | " + pvec(rho, K12))
        P("R8e Z分格=" + std + " k=" + str(k) + " 后验误差 | " + " ".join(K12[i] + "=" + "{:.4e}".format(err[i]) for i in range(12)))

P("")
P("R8 (f)：split 四类检查")
for cls in range(4):
    v0 = []
    v1 = []
    wsum = 0.0
    n = 0
    for b in range(B_Zs.wb.size):
        if b % 4 != cls:
            continue
        jv = B_Zs.jac[b]
        if not (np.all(np.isfinite(jv)) and np.all(np.isfinite(B_Zs.stats[b])) and B_Zs.wb[b] > 0):
            continue
        v0.append(float(merge(jv, 2)[2, 4]) * 45.0)
        v1.append(float(merge(jv, 2)[2, 10]) * 45.0)
        wsum += B_Zs.wb[b]
        n += 1
    P("R8f 类别=" + str(cls) + " 用格数=" + str(n) + " | 中位数(d_g0 导数x45)=" + "{:.4e}".format(float(np.median(v0))) +
      " 中位数(d_g1 导数x45)=" + "{:.4e}".format(float(np.median(v1))) + " | sum weight_bin=" + "{:.4e}".format(wsum))

P("")
P("R8 (g)：FSH1 与 FSH2 的 rho 逐个相减（只用Z、两者，merged、含Q、k=2）")
for model in ["Z", "ZJ"]:
    r1_ = RA[True][(model, 2)][2]
    r2_ = R8E_main[("merged", 2)][1]
    dif = r1_ - r2_
    imax = int(np.argmax(np.abs(dif)))
    P("R8g model=" + model + " 最大差=" + "{:+.4f}".format(dif[imax]) + "（" + K12[imax] + "：FSH1 " + f4(r1_[imax]) + " FSH2 " + f4(r2_[imax]) + "）")
    P("R8g model=" + model + " 逐参数差 | " + " ".join(K12[i] + "=" + "{:+.4f}".format(dif[i]) for i in range(12)))
    dt = [K12[i] + "(F1:" + tier(r1_[i]) + " F2:" + tier(r2_[i]) + ")" for i in range(12) if tier(r1_[i]) != tier(r2_[i])]
    P("R8g model=" + model + " 分档不同的参数：" + (" ".join(dt) if dt else "无"))

with open(ROOT + r"\studies\REV3-r2\REV3_table.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(out) + "\n")
