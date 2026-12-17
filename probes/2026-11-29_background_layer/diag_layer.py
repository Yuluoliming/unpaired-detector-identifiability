import os, sys, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import bg_layer as B, bg_fitlayer as F

z = np.load(B.CACHE)
def rec_of(res, cell):
    a = np.load(F.OUTN) if os.path.exists(F.OUTN) else None
    keys = ("xc","dc","fc","sc","xw","dw","fw","sw","s0","mu_b","v_b","var_mu","var_v","cov_muv","q_b","Vq","q_cov","q_beta","q_chi2","q_ndf","sd2")
    return {k: a["%s_%d_%s" % (res, cell, k)] for k in keys}

for res, cell in (("Z", 4), ("J", 3)):
    r = rec_of(res, cell)
    A, y, nc, xw = F.rows(r)
    u, C, chi2 = F.iter_fit(A, y, xw, r["sw"], nc)
    pred = A @ u
    pull = (y - pred) / np.sqrt(np.clip(y, 1, None))
    print(res, cell, "ctrl pull: mean %.2f sd %.2f | first %.2f %.2f %.2f | last %.2f %.2f %.2f"
          % (pull[:nc].mean(), pull[:nc].std(), *pull[:3], *pull[nc-3:nc]))
    print("   ctrl y/pred ratios:", np.round((y[:nc] / pred[:nc])[:6], 3), "...", np.round((y[:nc] / pred[:nc])[-6:], 3))
    print("   win pull: mean %.2f sd %.2f max %.1f" % (pull[nc:].mean(), pull[nc:].std(), np.abs(pull[nc:]).max()))
    # toy variance of k and B
    rng = np.random.default_rng(1)
    T = 400
    N_m = float((r["dw"].sum() - 1.5 * r["sw"].sum()))
    K = np.concatenate([1.5 + 0.1 * r["xc"], 1.5 + 0.1 * xw])
    Sq = np.concatenate([r["sc"], r["sw"]])
    S = rng.poisson(np.broadcast_to(Sq, (T, Sq.size))).astype(float)
    base = np.concatenate([r["fc"] * N_m, r["fw"] * N_m])
    Y = rng.poisson(np.clip(base[None, :] + K[None, :] * S, 0, None)).astype(float)
    uu, Cov, _ = F.iter_fit(A, Y, xw, r["sw"], nc)
    Jb = np.stack([r["sw"], xw * r["sw"]], 1)
    B_hat = uu[:, 1] * r["sw"].sum() + uu[:, 2] * (xw * r["sw"]).sum()
    B_true = float((K[nc:] * r["sw"]).sum())
    sB = np.sqrt(np.einsum("bi,tij,bj->t", Jb, Cov[:, 1:, 1:], Jb))
    print("   toy: sd(k0) %.4f vs %.4f | sd(k1) %.4f vs %.4f | sd(B) %.2f vs sB %.2f | corr(k0,k1) emp %.3f cov %.3f"
          % (uu[:,1].std(), np.sqrt(Cov[:,1,1].mean()), uu[:,2].std(), np.sqrt(Cov[:,2,2].mean()),
             (B_hat-B_true).std(), sB.mean(), np.corrcoef(uu[:,1], uu[:,2])[0,1],
             Cov[:,1,2].mean()/np.sqrt(Cov[:,1,1].mean()*Cov[:,2,2].mean())))
