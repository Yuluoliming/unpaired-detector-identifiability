import sys, json, math
import numpy as np
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

E_LO = np.array([3.5,4,5,6,7,7.5,8,8.5,9,9.5,10,11,12,13,14,16,18,20,25,30,40,1e9])
E_HI = np.array([3.5,6,8,10,11,12,12.5,13,13.5,14,15,16,17,18,20,22,25,30,40,60,1e9])
def _pt_edges():
    e = [10.0]
    while e[-1]*1.10 < 64:
        e.append(e[-1]*1.10)
    e.append(64.0)
    return np.array(e)
PT = _pt_edges()
PRE = np.exp(np.linspace(math.log(8.99), math.log(150.01), 121))
Y = np.array([0,0.3,0.6,0.9,1.2,1.6,2.0,2.4])
YT = np.array([0,0.3,0.6,0.9,1.2,1.5,1.8,2.1,2.4,10.0])
DP = np.array([i*0.05 for i in range(13)]+[3.2])
EH = np.array([i*0.3 for i in range(9)])
XL = math.log(22/30)

def binof(v, e, clip=False):
    i = np.searchsorted(e, v, side="right") - 1
    if clip:
        i = np.clip(i, 0, len(e)-2)
    return i

def curve(x, par):
    s0, n0, c = par[..., 0], par[..., 1], par[..., 2]
    xm = np.maximum(x, XL)
    return s0 - n0*xm - 0.5*c*xm**2 - (n0 + c*XL)*np.minimum(x-XL, 0)

def design_row(xk):
    xmk = np.maximum(xk, XL)
    return np.stack([np.ones_like(xk), -xk, -(0.5*xmk**2 + XL*np.minimum(xk-XL, 0))], axis=-1)

def data_v(d, cj):
    cells = np.array(cj["cells"])
    cs = np.array([float(c) for c in cj["c"]])
    reg = d["region"]
    cell = d["cell"]
    v = np.zeros(len(reg))
    v[reg == 1] = 1.0
    vv = np.full(len(v), -0.75)
    for ce, c in zip(cells, cs):
        vv[cell == ce] = -c
    neg = reg == -1
    v[neg] = vv[neg]
    return v

def fit_spectrum(G, d_lo, d_hi, d_pt, v_pt, maxit=3000, tol=1e-6, verbose=False):
    B, xg, ilo, ihi, ipt, iy = G["B"], G["xg"], G["ilo"], G["ihi"], G["ipt"], G["iy"]
    e1 = np.ones(21)
    e2 = np.ones(20)
    free1 = (E_LO[1:] <= 14) & (d_lo > 0)
    free2 = (E_HI[1:] <= 20) & (d_hi > 0)
    valid = d_pt > 300
    assert all(valid[j].sum() >= 5 for j in range(7))
    par = np.tile(np.array([0.0, 5.0, 1.0]), (7, 1))
    xk_all = np.log(np.sqrt(PT[:-1]*PT[1:])/30)
    jj, kk = np.nonzero(valid)
    A = np.zeros((len(jj), 21))
    dr = design_row(xk_all[kk])
    for n, j in enumerate(jj):
        A[n, 3*j:3*j+3] = dr[n]
    wt = d_pt[jj, kk]**2 / v_pt[jj, kk]
    hasbin = ipt >= 0
    def pred():
        return B*np.exp(curve(xg, par[iy]))*e1[ilo]*e2[ihi]
    passes = 0
    change = np.inf
    for it in range(maxit):
        passes += 1
        W = pred()
        s1 = np.bincount(ilo, weights=W, minlength=21)
        u1 = np.ones(21)
        u1[free1] = d_lo[free1]/s1[free1]
        e1 = e1*u1
        W = pred()
        s2 = np.bincount(ihi, weights=W, minlength=20)
        u2 = np.ones(20)
        u2[free2] = d_hi[free2]/s2[free2]
        e2 = e2*u2
        W = pred()
        m_pt = np.bincount(iy[hasbin]*20+ipt[hasbin], weights=W[hasbin], minlength=140).reshape(7, 20)
        r = np.log(d_pt[jj, kk]/m_pt[jj, kk])
        AtW = A.T*wt
        step = np.linalg.solve(AtW@A, AtW@r)
        par = par + 0.7*step.reshape(7, 3)
        change = max(np.abs(np.log(u1[free1])).max() if free1.any() else 0,
                     np.abs(np.log(u2[free2])).max() if free2.any() else 0,
                     np.abs(step).max())
        if verbose and (it % 50 == 0):
            print(it, change)
        if change < tol:
            break
    return par, e1, e2, passes, change, free1, free2, valid

def nodes_from(yb, absy_pre, wstep):
    yc = np.zeros(7)
    for j in range(7):
        m = yb == j
        yc[j] = (wstep[m]*absy_pre[m]).sum()/wstep[m].sum()
    return yc

def w0_rows(b, x, absy_pre, par, yc):
    j0 = np.clip(np.searchsorted(yc, absy_pre, side="right")-1, 0, 5)
    f = np.clip((absy_pre-yc[j0])/(yc[j0+1]-yc[j0]), 0, 2)
    return b*np.exp(curve(x, par[j0])*(1-f) + curve(x, par[j0+1])*f)

def rake(w0, t1b, t2b, g1, g2, maxit=200, tol=1e-4):
    n1sz, n2sz = g1.size, g2.size
    T1 = np.ones(n1sz)
    T2 = np.ones(n2sz)
    rounds = 0
    move = np.inf
    for it in range(maxit):
        rounds += 1
        m1 = np.bincount(t1b, weights=w0*T2[t2b], minlength=n1sz)
        n1 = np.zeros(n1sz)
        ok1 = m1 > 0
        n1[ok1] = g1[ok1]/m1[ok1]
        m2 = np.bincount(t2b, weights=w0*n1[t1b], minlength=n2sz)
        ok = (g2 >= 100) & (m2 > 0)
        n2 = np.ones(n2sz)
        n2[ok] = g2[ok]/m2[ok]
        n2 = n2*(g2[ok].sum()/(n2[ok]*g2[ok]).sum())
        sel = (n1 > 0) & (T1 > 0)
        mv1 = np.abs(np.log(n1[sel]/T1[sel])).max()
        mv2 = np.abs(np.log(n2/T2)).max()
        move = max(mv1, mv2)
        T1, T2 = n1, n2
        if move < tol:
            break
    return T1, T2, rounds, move
