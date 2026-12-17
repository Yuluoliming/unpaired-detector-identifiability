import sys, numpy as np
sys.stdout.reconfigure(encoding="utf-8")
KIT = r"D:\otus_program_data\weights_background_review_kit"
OUT = r"C:\Users\AhrixMarin\Desktop\otus_program\studies\REV22"

E_LO = np.array([3.5,4,5,6,7,7.5,8,8.5,9,9.5,10,11,12,13,14,16,18,20,25,30,40,1e9])
E_HI = np.array([3.5,6,8,10,11,12,12.5,13,13.5,14,15,16,17,18,20,22,25,30,40,60,1e9])
def _pt_edges():
    e=[10.0]
    while e[-1]*1.10 < 64:
        e.append(e[-1]*1.10)
    e.append(64.0)
    return np.array(e)
PT = _pt_edges()
PRE = np.exp(np.linspace(np.log(8.99), np.log(150.01), 121))
Y = np.array([0,0.3,0.6,0.9,1.2,1.6,2.0,2.4])
YT = np.array([0,0.3,0.6,0.9,1.2,1.5,1.8,2.1,2.4,10.0])
DP = np.array([round(0.05*i,2) for i in range(13)]+[3.2])
EH = np.array([round(0.3*i,1) for i in range(9)])
XL = np.log(22/30)

def binof(v, e, clip=True):
    i = np.searchsorted(e, v, side="right") - 1
    if clip:
        return np.clip(i, 0, len(e)-2)
    return np.where((i<0)|(i>len(e)-2), -1, i)

def Lcurve(x, s0, n0, c):
    xm = np.maximum(x, XL)
    return s0 - n0*xm - 0.5*c*xm**2 - (n0 + c*XL)*np.minimum(x-XL, 0.0)

def fit_spectrum(ilo, ihi, ipt, iy, B, xg, d_lo, d_hi, d_pt, v_pt, maxpass=3000, tol=1e-6, verbose=False):
    """groups -> par(7x3), e1, e2, passes, last change"""
    nlo, nhi, ny, npt = len(E_LO)-1, len(E_HI)-1, len(Y)-1, len(PT)-1
    free1 = (E_LO[1:] <= 14) & (d_lo > 0)
    free2 = (E_HI[1:] <= 20) & (d_hi > 0)
    valid = d_pt > 300
    assert all(valid[j].sum() >= 5 for j in range(ny)), "fewer than 5 valid bins"
    e1 = np.ones(nlo); e2 = np.ones(nhi)
    par = np.tile(np.array([0.0,5.0,1.0]), (ny,1))
    # design rows
    xk = np.log(np.sqrt(PT[:-1]*PT[1:])/30.0)
    xmk = np.maximum(xk, XL)
    base = np.stack([np.ones(npt), -xk, -(0.5*xmk**2 + XL*np.minimum(xk-XL,0.0))], axis=1)  # npt x 3
    vj, vk = np.nonzero(valid)
    A = np.zeros((len(vj), 3*ny))
    for r,(j,k) in enumerate(zip(vj,vk)):
        A[r, 3*j:3*j+3] = base[k]
    wts = d_pt[vj,vk]**2 / v_pt[vj,vk]
    ptmask = ipt >= 0
    ptflat = iy[ptmask]*npt + ipt[ptmask]
    def Wof():
        L = Lcurve(xg, par[iy,0], par[iy,1], par[iy,2])
        return B*np.exp(L)*e1[ilo]*e2[ihi]
    change = np.inf; passes = 0
    for it in range(maxpass):
        passes += 1
        W = Wof()
        den = np.bincount(ilo, weights=W, minlength=nlo)
        u1 = np.ones(nlo); m = free1 & (den>0)
        u1[m] = d_lo[m]/den[m]
        e1 = e1*u1
        W = Wof()
        den = np.bincount(ihi, weights=W, minlength=nhi)
        u2 = np.ones(nhi); m = free2 & (den>0)
        u2[m] = d_hi[m]/den[m]
        e2 = e2*u2
        W = Wof()
        mpt = np.bincount(ptflat, weights=W[ptmask], minlength=ny*npt).reshape(ny,npt)
        mv = mpt[vj,vk]
        ok = mv > 0
        r = np.log(d_pt[vj,vk][ok]/mv[ok])
        Ao = A[ok]; wo = wts[ok]
        N = Ao.T @ (Ao*wo[:,None]); g = Ao.T @ (wo*r)
        step = np.linalg.solve(N, g)
        par = par + 0.7*step.reshape(ny,3)
        change = max(np.abs(np.log(u1[free1])).max() if free1.any() else 0,
                     np.abs(np.log(u2[free2])).max() if free2.any() else 0,
                     np.abs(step).max())
        if verbose and it%50==0: print(it, change)
        if change < tol: break
    return par, e1, e2, passes, change

def rake(b1, b2, w0, g1, g2, n1bins=21*20*9, n2bins=13*8, maxround=200, tol=1e-4):
    """w0 weights of fit rows with flat T1 bin b1 and T2 bin b2. returns T1,T2,rounds,move"""
    T1 = np.ones(n1bins); T2 = np.ones(n2bins)
    # aggregate
    key = b1.astype(np.int64)*n2bins + b2
    uk, inv = np.unique(key, return_inverse=True)
    sw = np.bincount(inv, weights=w0)
    u1b = uk // n2bins; u2b = uk % n2bins
    rounds=0; move=np.inf
    for it in range(maxround):
        rounds += 1
        m1 = np.bincount(u1b, weights=sw*T2[u2b], minlength=n1bins)
        n1 = np.where(m1>0, g1/np.where(m1>0,m1,1), 0.0)
        m2 = np.bincount(u2b, weights=sw*n1[u1b], minlength=n2bins)
        okb = (g2>=100) & (m2>0)
        n2 = np.ones(n2bins)
        n2[okb] = g2[okb]/m2[okb]
        n2 = n2 * (g2[okb].sum()/(n2[okb]*g2[okb]).sum())
        mk = (n1>0)&(T1>0)
        mv1 = np.abs(np.log(n1[mk]/T1[mk])).max() if mk.any() else 0.0
        move = max(mv1, np.abs(np.log(n2/T2)).max())
        T1 = n1; T2 = n2
        if move < tol: break
    return T1, T2, rounds, move

def target_masses(mass_sb, p_same):
    n = len(mass_sb)
    order = np.argsort(mass_sb, kind="stable")
    q = np.empty(n); q[order] = (np.arange(n)+0.5)/n
    p = np.sort(p_same); N=len(p)
    qp = (np.arange(N)+0.5)/N
    return np.interp(q, qp, p)
