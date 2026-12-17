# -*- coding: utf-8 -*-
"""idn_lib v1 -- common code of the identifiability experiment (IDN) of otus_program.

Only numpy is imported at module level.  Objects of the repository (kernel, correction layer,
anchor grid, the frozen FND6b module) are passed in as arguments by the caller.
Conventions: an "event" is one opposite-sign muon pair; arrays of events have shape (n, 2) with
column 0 the positive muon and column 1 the negative muon.  r = pt_truth / pt_reco - 1.
"""
import hashlib
import math

import numpy as np

LIB_VERSION = "idn_lib v1 (2026-11-18)"
M_MU = 0.1056583745
PT_REF = 45.0
ETA_SPLIT = 1.2
ETA_MAX = 2.4
PART_P, PART_D, PART_T = 0, 1, 2          # prior side, data side, paired test
PART_EDGES = (0.4, 0.8)
N_BLOCK = 20
N_DIRS = 1000
N_SUB = 2000
BW_FACTORS = (0.5, 1.0, 2.0)
SEED_PART = 40260001
SEED_BLOCK = 40260002
SEED_DIRS = 40260003
SEED_ANTI = 40260005
SEED_SHUF = 40260006
SEED_KERN = 40260007
SHUF_GROUP = 16
HL_NAMES = ("m", "ptpair", "y", "acop", "deta", "pt_pos", "pt_neg", "eta_pos", "eta_neg")
XLOSS = ("swd10", "swd100", "swd1000", "mmd", "energy") + tuple("w1_" + k for k in HL_NAMES) + ("w1_sum",)
COSTS = ("cost_dir", "cost_lnpt", "cost_p4")
PROBES = (tuple("med_" + k for k in HL_NAMES) + tuple("s68_" + k for k in HL_NAMES)
          + ("mcos", "msin", "asym_pt"))
M_Z = 91.1876
T_SEEN = 5.0
T_BLIND = 3.0


# ----------------------------------------------------------------------------- files
def norm_sha256(path):
    """sha256 of a text file with CRLF turned into LF (the same on Windows and Linux)."""
    with open(path, "rb") as f:
        return hashlib.sha256(f.read().replace(b"\r\n", b"\n")).hexdigest()


# ----------------------------------------------------------------------------- world F (as in FND6c)
def world_f(F, cz, nmu_rows, grid, stride=1):
    """The pairs of F.build_world with their full-simulation reconstruction (2n muons, float64).
    Copied from the FND6c task book, section 2.1."""
    W = F.build_world(cz, nmu_rows, grid, stride)
    cg = np.asarray(grid.assign(cz["gen_pt1"], cz["gen_eta1"], cz["gen_pt2"], cz["gen_eta2"])["cell"])
    keep = np.zeros(cg.size, dtype=bool)
    for c in F.CELLS:
        keep[np.flatnonzero(cg == c)[:F.CAP_PER_CELL]] = True
    world = np.flatnonzero(keep)
    idx = world[np.asarray(nmu_rows)[world] == 2][::stride]
    if idx.size != W["n"]:
        raise RuntimeError("world_f: index does not match build_world")
    W["gpt"] = np.concatenate([cz["gen_pt1"][idx], cz["gen_pt2"][idx]]).astype(np.float64)
    if not np.array_equal(W["gpt"].astype(np.float32), W["pt"]):
        raise RuntimeError("world_f: generator pt does not match build_world")
    for k in ("pt", "eta", "phi"):
        W["r" + k] = np.concatenate([cz["reco_%s1" % k][idx], cz["reco_%s2" % k][idx]]).astype(np.float64)
    rq = np.concatenate([cz["reco_q1"][idx], cz["reco_q2"][idx]]).astype(np.int64)
    W["n_q_flip"] = int(np.count_nonzero(rq != W["q"].astype(np.int64)))
    W["n_rpt_bad"] = int(np.count_nonzero(~(W["rpt"] > 0.0)))
    return W


def kernel_center(MC, kernel, W):
    """Kernel residual at u = 1/2 of every muon of the world (float64).  As in FND6c."""
    import torch
    tq, tpt, teta, tphi = (torch.as_tensor(W[k]) for k in ("q", "pt", "eta", "phi"))
    layer = MC.B0sCorrection(kernel).eval()
    with torch.no_grad():
        _, center = layer.parts(tq, tpt, teta, tphi, torch.full((W["q"].size,), 0.5, dtype=torch.float32))
    return center.numpy().astype(np.float64)


def kernel_draw(kernel, W, seed):
    """One kernel draw of every muon of the world: residual r (-2 where pt_reco <= 0), eta, phi."""
    import torch
    tq, tpt, teta, tphi = (torch.as_tensor(W[k]) for k in ("q", "pt", "eta", "phi"))
    tz = torch.as_tensor(np.random.default_rng(seed).standard_normal((W["q"].size, 3)).astype(np.float32))
    with torch.no_grad():
        out = kernel(tq, tpt, teta, tphi, tz)
    ptk = out["pt_reco"].numpy().astype(np.float64)
    vk = ptk > 0.0
    r_k = np.where(vk, W["gpt"] / np.where(vk, ptk, 1.0) - 1.0, -2.0)
    return {"r": r_k, "eta": out["eta_reco"].numpy().astype(np.float64),
            "phi": out["phi_reco"].numpy().astype(np.float64)}


def injected_pt(MC, W, center, r_base, theta):
    """Reconstructed pt after the layer's formula is applied to the residual r_base.  As in FND6c."""
    rp = MC.corrected_residual(r_base, center, W["q"], W["pt"], W["eta"], W["phi"], theta)
    good = rp > -1.0
    return W["gpt"] / (1.0 + np.where(good, rp, 0.0)), good


def layer_residual(r_base, center, q, pt, eta, phi, kw):
    """Own numpy version of the layer's formula; kw has keys a, kappa, c, s, d (scalar or [barrel, endcap])."""
    ae = np.abs(np.asarray(eta, dtype=np.float64))
    g = np.where(ae < ETA_SPLIT, 0, np.where(ae < ETA_MAX, 1, 2))

    def par(name):
        v = np.broadcast_to(np.asarray(kw.get(name, 0.0), dtype=np.float64), (2,))
        return np.concatenate([v, [0.0]])[g]

    x = np.asarray(q, dtype=np.float64) * np.asarray(pt, dtype=np.float64) / PT_REF
    ph = np.asarray(phi, dtype=np.float64)
    return (center + (1.0 + par("kappa")) * (r_base - center)
            + x * (par("c") * np.cos(ph) + par("s") * np.sin(ph) + par("d")) + par("a"))


# ----------------------------------------------------------------------------- events
def pairs_of(a, n, swap):
    """(2n,) array of the world -> (n, 2) float64: column 0 the positive muon, column 1 the negative."""
    a = np.asarray(a)
    out = np.stack([a[:n], a[n:]], axis=1).astype(np.float64)
    out[swap] = out[swap][:, ::-1]
    return out


def split_parts(n):
    """Part (P / D / T) and block (0 .. N_BLOCK - 1) of each of n events."""
    u = np.random.default_rng(SEED_PART).random(n)
    part = np.where(u < PART_EDGES[0], PART_P, np.where(u < PART_EDGES[1], PART_D, PART_T)).astype(np.int8)
    block = np.random.default_rng(SEED_BLOCK).integers(0, N_BLOCK, n).astype(np.int16)
    return part, block


def make_events(W):
    """Events of a world: truth t*, full-simulation reconstruction x*, residual r, part and block."""
    n = int(W["n"])
    q = np.asarray(W["q"]).astype(np.int64)
    swap = q[:n] < 0
    E = {"n": n, "swap": swap, "n_same_sign": int(np.count_nonzero(q[:n] * q[n:] > 0)),
         "tpt": pairs_of(W["gpt"], n, swap), "teta": pairs_of(W["eta"], n, swap),
         "tphi": pairs_of(W["phi"], n, swap), "xpt": pairs_of(W["rpt"], n, swap),
         "xeta": pairs_of(W["reta"], n, swap), "xphi": pairs_of(W["rphi"], n, swap)}
    E["r"] = E["tpt"] / E["xpt"] - 1.0
    E["part"], E["block"] = split_parts(n)
    E["tm"] = pair_obs(E["tpt"], E["teta"], E["tphi"])["m"]
    return E


WORLD_KEYS = ("tpt", "teta", "tphi", "xpt", "xeta", "xphi", "part", "block", "swap")
AUX_KEYS = ("kr", "kde", "kdp", "center")


def save_world(path, E, aux):
    """Write the events and the kernel draws of a world to one compressed .npz file."""
    np.savez_compressed(path, **{k: E[k] for k in WORLD_KEYS}, **{k: aux[k] for k in AUX_KEYS})


def load_world(path):
    """Read a file written by save_world: (E, aux) as make_events and make_aux return them."""
    with np.load(path) as z:
        E = {k: z[k] for k in WORLD_KEYS}
        aux = {k: z[k] for k in AUX_KEYS}
    E["n"] = int(E["tpt"].shape[0])
    E["n_same_sign"] = 0
    E["r"] = E["tpt"] / E["xpt"] - 1.0
    E["tm"] = pair_obs(E["tpt"], E["teta"], E["tphi"])["m"]
    aux["n_invalid"] = 0
    return E, aux


# ----------------------------------------------------------------------------- kinematics
def p4(pt, eta, phi):
    px, py, pz = pt * np.cos(phi), pt * np.sin(phi), pt * np.sinh(eta)
    return np.stack([px, py, pz, np.sqrt(px * px + py * py + pz * pz + M_MU * M_MU)], axis=-1)


def pair_obs(pt, eta, phi):
    """High-level observables of events; inputs (n, 2)."""
    v = p4(pt, eta, phi)
    s = v[:, 0] + v[:, 1]
    m = np.sqrt(np.maximum(s[:, 3] ** 2 - s[:, 0] ** 2 - s[:, 1] ** 2 - s[:, 2] ** 2, 0.0))
    dphi = np.mod(phi[:, 0] - phi[:, 1] + math.pi, 2.0 * math.pi) - math.pi
    return {"m": m, "ptpair": np.hypot(s[:, 0], s[:, 1]),
            "y": 0.5 * np.log((s[:, 3] + s[:, 2]) / (s[:, 3] - s[:, 2])),
            "acop": math.pi - np.abs(dphi), "deta": eta[:, 0] - eta[:, 1],
            "pt_pos": pt[:, 0], "pt_neg": pt[:, 1], "eta_pos": eta[:, 0], "eta_neg": eta[:, 1]}


def feat_p4(pt, eta, phi):
    return p4(pt, eta, phi).reshape(pt.shape[0], 8)


def feat_hl(pt, eta, phi):
    o = pair_obs(pt, eta, phi)
    return np.stack([o[k] for k in HL_NAMES], axis=1)


def feature_scale(E):
    """Mean and standard deviation of both feature sets on the data side (part D)."""
    d = E["part"] == PART_D
    a, b = feat_p4(E["xpt"][d], E["xeta"][d], E["xphi"][d]), feat_hl(E["xpt"][d], E["xeta"][d], E["xphi"][d])
    return {"p4_mean": a.mean(axis=0), "p4_std": a.std(axis=0, ddof=1),
            "hl_mean": b.mean(axis=0), "hl_std": b.std(axis=0, ddof=1)}


def sig68(a):
    lo, hi = np.quantile(np.asarray(a, dtype=np.float64).ravel(), [0.16, 0.84])
    return 0.5 * float(hi - lo)


# ----------------------------------------------------------------------------- losses on samples
def slice_dirs(dim, n_dirs=N_DIRS, seed=SEED_DIRS):
    d = np.random.default_rng(seed).standard_normal((n_dirs, dim))
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def sorted_proj(X, dirs):
    return np.sort(X @ dirs.T, axis=0)


def swd2_per_dir(G, Xs, dirs, chunk=250):
    """Squared 2-Wasserstein distance along each direction; Xs = sorted_proj(X, dirs), equal sizes."""
    out = np.empty(dirs.shape[0])
    for i in range(0, dirs.shape[0], chunk):
        a = np.sort(G @ dirs[i:i + chunk].T, axis=0)
        out[i:i + chunk] = ((a - Xs[:, i:i + chunk]) ** 2).mean(axis=0)
    return out


def sqdist(A, B):
    return np.maximum((A * A).sum(axis=1)[:, None] + (B * B).sum(axis=1)[None, :] - 2.0 * (A @ B.T), 0.0)


def prep_block(Xp4, Xhl, dirs, n_sub=N_SUB):
    """Everything of one block that depends on the data side only."""
    xs = Xp4[:n_sub]
    dxx = sqdist(xs, xs)
    m = xs.shape[0]
    iu = np.triu_indices(m, 1)
    bw = float(np.sqrt(np.median(dxx[iu])))
    kxx = [float((np.exp(-dxx / (2.0 * (f * bw) ** 2)).sum() - m) / (m * (m - 1))) for f in BW_FACTORS]
    exx = float(np.sqrt(dxx).sum() / (m * (m - 1)))
    return {"Xs": sorted_proj(Xp4, dirs), "xs": xs, "bw": bw, "kxx": kxx, "exx": exx,
            "hl_sorted": np.sort(Xhl, axis=0), "dirs": dirs}


def eval_block(pre, Gp4, Ghl):
    """All sample losses of one generated block against the prepared data block."""
    out = {}
    v = swd2_per_dir(Gp4, pre["Xs"], pre["dirs"])
    out["swd10"], out["swd100"], out["swd1000"] = float(v[:10].mean()), float(v[:100].mean()), float(v.mean())
    gs = Gp4[:pre["xs"].shape[0]]
    n = gs.shape[0]
    dgg, dgx = sqdist(gs, gs), sqdist(gs, pre["xs"])
    mmd = 0.0
    for f, kxx in zip(BW_FACTORS, pre["kxx"]):
        h2 = 2.0 * (f * pre["bw"]) ** 2
        mmd += (np.exp(-dgg / h2).sum() - n) / (n * (n - 1)) + kxx - 2.0 * np.exp(-dgx / h2).mean()
    out["mmd"] = float(mmd)
    out["energy"] = float(2.0 * np.sqrt(dgx).mean() - np.sqrt(dgg).sum() / (n * (n - 1)) - pre["exx"])
    w = np.abs(np.sort(Ghl, axis=0) - pre["hl_sorted"]).mean(axis=0)
    for k, name in enumerate(HL_NAMES):
        out["w1_" + name] = float(w[k])
    out["w1_sum"] = float(w.sum())
    return out


def cost_terms(tpt, teta, tphi, gpt, geta, gphi, p4_std):
    """Transport-type terms: they compare each generated event with the truth it was generated from."""
    cosang = (np.cos(tphi - gphi) + np.sinh(teta) * np.sinh(geta)) / (np.cosh(teta) * np.cosh(geta))
    dv = (feat_p4(gpt, geta, gphi) - feat_p4(tpt, teta, tphi)) / p4_std
    return {"cost_dir": float((1.0 - cosang).mean()), "cost_lnpt": float((np.log(gpt / tpt) ** 2).mean()),
            "cost_p4": float((dv * dv).mean())}


# ----------------------------------------------------------------------------- response readouts
def readout(E, cand, sel):
    """How wrong the per-muon response of a candidate is, on the events sel (truth known)."""
    tpt, teta, tphi = E["tpt"][sel], E["teta"][sel], E["tphi"][sel]
    rt = E["r"][sel]
    rc = tpt / cand["pt"][sel] - 1.0
    st = sig68(rt)
    mt = E["tm"][sel]
    qt = np.log(pair_obs(E["xpt"][sel], E["xeta"][sel], E["xphi"][sel])["m"] / mt)
    qc = np.log(pair_obs(cand["pt"][sel], cand["eta"][sel], cand["phi"][sel])["m"] / mt)
    lim = 5.0 * sig68(rc)
    cc = np.clip(rc, -lim, lim)
    out = {"width_ratio": sig68(rc) / st, "med_shift": float(np.median(rc) - np.median(rt)) / st,
           "disp": sig68(rc - rt) / st, "corr_pm": float(np.corrcoef(cc[:, 0], cc[:, 1])[0, 1]),
           "mass_width_ratio": sig68(qc) / sig68(qt), "mass_shift": float(np.median(qc) - np.median(qt)),
           "sig68_true": st, "n": int(rt.shape[0])}
    barrel = np.abs(teta) < ETA_SPLIT
    for name, mask in (("pos_bar", barrel[:, 0]), ("pos_end", ~barrel[:, 0]),
                       ("neg_bar", barrel[:, 1]), ("neg_end", ~barrel[:, 1])):
        col = 0 if name.startswith("pos") else 1
        out["width_ratio_" + name] = sig68(rc[mask, col]) / sig68(rt[mask, col])
        out["med_shift_" + name] = float(np.median(rc[mask, col]) - np.median(rt[mask, col])) / sig68(rt[mask, col])
    return out


# ----------------------------------------------------------------------------- blocks
def block_sets(E, n_sub=N_SUB):
    """For each block: the events of part P and of part D that are used, cut to a common size."""
    out = []
    for b in range(N_BLOCK):
        ip = np.flatnonzero((E["part"] == PART_P) & (E["block"] == b))
        idd = np.flatnonzero((E["part"] == PART_D) & (E["block"] == b))
        nb = min(ip.size, idd.size)
        out.append((ip[:nb], idd[:nb]))
    return out


def used_p(E):
    m = np.zeros(E["n"], dtype=bool)
    for ip, idd in block_sets(E):
        m[ip] = True
    return m


def probe_stats(pt, eta, phi):
    """Summary statistics of one sample of events, in the units of the observables."""
    o = pair_obs(pt, eta, phi)
    out = {}
    for k in HL_NAMES:
        lo, md, hi = np.quantile(o[k], [0.16, 0.5, 0.84])
        out["med_" + k], out["s68_" + k] = float(md), 0.5 * float(hi - lo)
    w = (o["m"] >= 86.0) & (o["m"] < 96.0)
    dm = o["m"][w] - M_Z
    out["mcos"], out["msin"] = float((dm * np.cos(phi[w, 0])).mean()), float((dm * np.sin(phi[w, 0])).mean())
    out["asym_pt"] = float(np.median(np.log(pt[:, 0] / pt[:, 1])))
    return out


# ----------------------------------------------------------------------------- candidates (wrong responses)
def cand_true(E):
    return {"pt": E["xpt"], "eta": E["xeta"], "phi": E["xphi"], "n_invalid": 0}


def cand_from_world(E, pt2n, eta2n=None, phi2n=None, good2n=None):
    """Candidate from per-muon arrays of the world (2n); invalid muons fall back to the full simulation."""
    n, swap = E["n"], E["swap"]
    pt = pairs_of(pt2n, n, swap)
    bad = ~(pt > 0.0) | ~np.isfinite(pt)
    if good2n is not None:
        bad |= pairs_of(np.asarray(good2n, dtype=np.float64), n, swap) < 0.5
    pt = np.where(bad, E["xpt"], pt)
    eta = E["xeta"] if eta2n is None else np.where(bad, E["xeta"], pairs_of(eta2n, n, swap))
    phi = E["xphi"] if phi2n is None else np.where(bad, E["xphi"], pairs_of(phi2n, n, swap))
    return {"pt": pt, "eta": eta, "phi": phi, "n_invalid": int(np.count_nonzero(bad))}


def cand_anti(E, delta, seed=SEED_ANTI):
    """Opposite shifts of the two muons of each pair, ln pt -> ln pt +- g with g ~ N(0, delta^2)."""
    g = delta * np.random.default_rng(seed).standard_normal(E["n"])
    return {"pt": E["xpt"] * np.exp(np.stack([g, -g], axis=1)), "eta": E["xeta"], "phi": E["xphi"], "n_invalid": 0}


def shuffle_source(E, frac, seed=SEED_SHUF, group=SHUF_GROUP, n_sub=N_SUB):
    """src[i]: the event whose reconstruction is handed to the truth of event i.  Among the used events
    of part P, each block is cut into its first n_sub events and the rest; inside each piece the events
    are sorted by truth mass and cut into groups, and a fraction frac of each group exchanges its
    reconstruction cyclically.  Everywhere else src[i] = i.  The set of reconstructed events of every
    block, and of its first n_sub events, is therefore unchanged."""
    rng = np.random.default_rng(seed)
    src = np.arange(E["n"], dtype=np.int64)
    for ip, idd in block_sets(E):
        for piece in (ip[:n_sub], ip[n_sub:]):
            idx = piece[np.argsort(E["tm"][piece], kind="stable")]
            for i in range(0, idx.size, group):
                g = idx[i:i + group]
                k = int(round(frac * g.size))
                if k >= 2:
                    sel = rng.permutation(g)[:k]
                    src[sel] = np.roll(sel, 1)
    return src


def cand_shuffle(E, frac, seed=SEED_SHUF):
    src = shuffle_source(E, frac, seed)
    return {"pt": E["xpt"][src], "eta": E["xeta"][src], "phi": E["xphi"][src], "n_invalid": 0,
            "n_moved": int(np.count_nonzero(src != np.arange(E["n"])))}


# ----------------------------------------------------------------------------- the evaluation of B2
def evaluate_candidates(E, cands, n_dirs=N_DIRS, n_sub=N_SUB, log=None):
    """Every candidate against the data side, block by block, paired with the true response.
    Three kinds of reading: sample losses that see only the generated events (XLOSS), terms that
    compare each generated event with its own truth (COSTS), and summary statistics (PROBES)."""
    sc = feature_scale(E)
    dirs = slice_dirs(8, n_dirs)
    names = list(cands)
    L0, C0 = {k: [] for k in XLOSS}, {k: [] for k in COSTS}
    PN = {k: [] for k in PROBES}
    D = {nm: {k: [] for k in XLOSS} for nm in names}
    C = {nm: {k: [] for k in COSTS} for nm in names}
    PD = {nm: {k: [] for k in PROBES} for nm in names}
    n_b = []

    def feats(c, idx):
        a = (feat_p4(c["pt"][idx], c["eta"][idx], c["phi"][idx]) - sc["p4_mean"]) / sc["p4_std"]
        b = (feat_hl(c["pt"][idx], c["eta"][idx], c["phi"][idx]) - sc["hl_mean"]) / sc["hl_std"]
        return a, b

    def costs(c, ip):
        return cost_terms(E["tpt"][ip], E["teta"][ip], E["tphi"][ip], c["pt"][ip], c["eta"][ip],
                          c["phi"][ip], sc["p4_std"])

    true = cand_true(E)
    for b, (ip, idd) in enumerate(block_sets(E, n_sub)):
        n_b.append(int(ip.size))
        pre = prep_block(*feats(true, idd), dirs, n_sub)
        l0, c0 = eval_block(pre, *feats(true, ip)), costs(true, ip)
        sx = probe_stats(true["pt"][idd], true["eta"][idd], true["phi"][idd])
        s0 = probe_stats(true["pt"][ip], true["eta"][ip], true["phi"][ip])
        for k in XLOSS:
            L0[k].append(l0[k])
        for k in COSTS:
            C0[k].append(c0[k])
        for k in PROBES:
            PN[k].append(s0[k] - sx[k])
        for nm in names:
            c = cands[nm]
            lc, cc = eval_block(pre, *feats(c, ip)), costs(c, ip)
            s1 = probe_stats(c["pt"][ip], c["eta"][ip], c["phi"][ip])
            for k in XLOSS:
                D[nm][k].append(lc[k] - l0[k])
            for k in COSTS:
                C[nm][k].append(cc[k])
            for k in PROBES:
                PD[nm][k].append(s1[k] - s0[k])
        if log is not None:
            log("block %d of %d done (n_b = %d)" % (b + 1, N_BLOCK, ip.size))

    def paired(d):
        d = np.asarray(d, dtype=np.float64)
        mean, se = float(d.mean()), float(d.std(ddof=1) / math.sqrt(d.size))
        return {"d_mean": mean, "d_se": se, "t": (mean / se) if se > 0.0 else None,
                "max_abs": float(np.abs(d).max())}

    selp = used_p(E)
    null_se = {k: float(np.std(PN[k], ddof=1) / math.sqrt(N_BLOCK)) for k in PROBES}
    res = {"n_b": n_b, "n_used": int(selp.sum()), "scale": {k: [float(x) for x in v] for k, v in sc.items()},
           "floor": {k: {"mean": float(np.mean(L0[k])), "sd": float(np.std(L0[k], ddof=1))} for k in XLOSS},
           "cost_true": {k: float(np.mean(C0[k])) for k in COSTS},
           "probe_null": {k: {"mean": float(np.mean(PN[k])), "se": null_se[k]} for k in PROBES},
           "readout_true": readout(E, true, selp), "cands": {}}
    for nm in names:
        r = {"loss": {k: paired(D[nm][k]) for k in XLOSS}, "cost": {}, "probe": {},
             "readout": readout(E, cands[nm], selp), "n_invalid": int(cands[nm].get("n_invalid", 0))}
        for k in COSTS:
            p = paired(np.asarray(C[nm][k]) - np.asarray(C0[k]))
            p["ratio"] = float(np.mean(C[nm][k]) / np.mean(C0[k]))
            r["cost"][k] = p
        for k in PROBES:
            dm = float(np.mean(PD[nm][k]))
            r["probe"][k] = {"d_mean": dm, "z": (dm / null_se[k]) if null_se[k] > 0.0 else None}
        res["cands"][nm] = r
    return res


def kind_of(k):
    return "cost" if k in COSTS else ("probe" if k in PROBES else "loss")


def seen(entry):
    """Loss or cost: the paired difference is positive beyond T_SEEN standard errors.
    Probe: the shift is beyond T_SEEN errors of the two-sample comparison, either sign."""
    if "z" in entry:
        return bool(entry["z"] is not None and abs(entry["z"]) >= T_SEEN)
    return bool(entry["t"] is not None and entry["t"] >= T_SEEN)


def blind(entry):
    v = entry["z"] if "z" in entry else entry["t"]
    return bool(v is None or abs(v) < T_BLIND)


def thresholds(res, families):
    """families: {family: [(strength, candidate name), ...]}.  For every reading, the smallest positive
    strength from which that reading sees every larger member of the family (None: not even the largest)."""
    out = {}
    for fam, members in families.items():
        pos = sorted((s, nm) for s, nm in members if s > 0)
        out[fam] = {}
        for k in XLOSS + COSTS + PROBES:
            thr = None
            for s, nm in reversed(pos):
                if seen(res["cands"][nm][kind_of(k)][k]):
                    thr = s
                else:
                    break
            out[fam][k] = thr
    return out


def judge_b2(res, families):
    """Readings of B2, written down before the run (design notes, section 5)."""
    c = res["cands"]
    top = max(families["shuf"])[1]
    v_exact = all(c[nm]["loss"][k]["max_abs"] <= 1e-9 for s, nm in families["shuf"] for k in XLOSS)
    v_power = (seen(c["A_p5e-2"]["loss"]["swd1000"]) and seen(c["A_p5e-2"]["loss"]["w1_m"])
               and seen(c["K_p1"]["loss"]["w1_m"]) and seen(c["A_p1e-3"]["probe"]["med_m"]))
    full = c[top]["readout"]
    out = {"V": "V1" if (v_exact and v_power) else "V0", "V_exact": bool(v_exact), "V_power": bool(v_power),
           "S": "S1" if (full["width_ratio"] >= 3.0 and 0.9 <= full["mass_width_ratio"] <= 1.1) else "S2",
           "shuf_width_ratio": full["width_ratio"], "shuf_mass_width_ratio": full["mass_width_ratio"],
           "shuf_cost_ratio": c[top]["cost"]["cost_lnpt"]["ratio"]}
    mass_probes = ("med_m", "s68_m", "mcos", "msin")
    d_small = [nm for s, nm in families["d"] if abs(s) <= 8.0e-3 + 1e-12]
    out["M"] = "M1" if (all(blind(c[nm]["probe"][k]) for nm in d_small for k in mass_probes)
                        and seen(c["A_p1e-3"]["probe"]["med_m"]) and seen(c["C_p5e-3"]["probe"]["mcos"])) else "M2"
    d8 = c["D_p8e-3"]["probe"]
    out["Y"] = "Y1" if (seen(d8["asym_pt"]) or seen(d8["med_pt_pos"]) or seen(d8["med_pt_neg"])) else "Y2"
    out["N"] = "N1" if all(blind(c[nm]["probe"][k]) for s, nm in families["anti"] for k in ("med_m", "s68_m")) else "N2"
    out["C"] = ("C1" if c["K_m0.2"]["cost"]["cost_lnpt"]["ratio"] < 1.0 < c["K_p0.2"]["cost"]["cost_lnpt"]["ratio"]
                else "C2")
    out["thresholds"] = thresholds(res, families)
    return out


# ----------------------------------------------------------------------------- the candidate list of B2
B2_LAYER = [("A_p2e-4", "A", 2.0e-4, {"a": 2.0e-4}), ("A_p1e-3", "A", 1.0e-3, {"a": 1.0e-3}),
            ("A_p5e-3", "A", 5.0e-3, {"a": 5.0e-3}), ("A_p2e-2", "A", 2.0e-2, {"a": 2.0e-2}),
            ("A_p5e-2", "A", 5.0e-2, {"a": 5.0e-2}),
            ("K_m0.2", "kappa", -0.2, {"kappa": -0.2}), ("K_m0.05", "kappa", -0.05, {"kappa": -0.05}),
            ("K_p0.05", "kappa", 0.05, {"kappa": 0.05}), ("K_p0.1", "kappa", 0.1, {"kappa": 0.1}),
            ("K_p0.2", "kappa", 0.2, {"kappa": 0.2}), ("K_p0.5", "kappa", 0.5, {"kappa": 0.5}),
            ("K_p1", "kappa", 1.0, {"kappa": 1.0}),
            ("C_p3e-4", "c", 3.0e-4, {"c": 3.0e-4}), ("C_p1e-3", "c", 1.0e-3, {"c": 1.0e-3}),
            ("C_p5e-3", "c", 5.0e-3, {"c": 5.0e-3}), ("C_p2e-2", "c", 2.0e-2, {"c": 2.0e-2}),
            ("D_p2e-3", "d", 2.0e-3, {"d": 2.0e-3}), ("D_p8e-3", "d", 8.0e-3, {"d": 8.0e-3}),
            ("D_p2.4e-2", "d", 2.4e-2, {"d": 2.4e-2})]
B2_ANTI = [("N_0.005", 0.005), ("N_0.01", 0.01), ("N_0.02", 0.02), ("N_0.04", 0.04), ("N_0.08", 0.08)]
B2_SHUF = [("S_0.1", 0.1), ("S_1", 1.0)]


def b2_families():
    fam = {"A": [], "kappa": [], "c": [], "d": [], "anti": [(s, nm) for nm, s in B2_ANTI],
           "shuf": [(s, nm) for nm, s in B2_SHUF]}
    for nm, f, s, kw in B2_LAYER:
        fam[f].append((s, nm))
    return fam


def b2_candidates(E, W, layer_pt, kern=None):
    """All candidates of B2.  layer_pt(kw) -> (pt of the 2n muons, good) for the layer applied to the
    full-simulation residual; kern: output of kernel_draw or None."""
    cands = {}
    for nm, f, s, kw in B2_LAYER:
        pt, good = layer_pt(kw)
        cands[nm] = cand_from_world(E, pt, good2n=good)
    for nm, s in B2_ANTI:
        cands[nm] = cand_anti(E, s)
    for nm, s in B2_SHUF:
        cands[nm] = cand_shuffle(E, s)
    if kern is not None:
        ok = kern["r"] > -1.0
        cands["KERN"] = cand_from_world(E, W["gpt"] / (1.0 + np.where(ok, kern["r"], 0.0)),
                                        kern["eta"], kern["phi"], ok)
    return cands


# ----------------------------------------------------------------------------- a toy world (no repository needed)
def toy_world(n, seed=1):
    """A made-up world with the keys of world_f plus 'center': Z-like pairs and a simple response."""
    rng = np.random.default_rng(seed)
    m = np.clip(91.19 + 1.25 * np.tan(math.pi * (rng.random(n) - 0.5)), 70.0, 110.0)
    ptz, phiz, yz = rng.exponential(8.0, n), rng.uniform(-math.pi, math.pi, n), rng.normal(0.0, 1.2, n)
    ct, ph = rng.uniform(-1.0, 1.0, n), rng.uniform(-math.pi, math.pi, n)
    st = np.sqrt(1.0 - ct * ct)
    k = 0.5 * np.sqrt(np.maximum(m * m - 4.0 * M_MU * M_MU, 0.0))
    d = np.stack([k * st * np.cos(ph), k * st * np.sin(ph), k * ct], axis=1)
    ez = np.sqrt(m * m + ptz * ptz)
    bx, by = ptz * np.cos(phiz) / ez, ptz * np.sin(phiz) / ez
    b2 = bx * bx + by * by
    gam = 1.0 / np.sqrt(1.0 - b2)
    out = []
    for sgn in (1.0, -1.0):
        p = sgn * d
        e = np.full(n, 0.5) * m
        bp = bx * p[:, 0] + by * p[:, 1]
        f = (gam - 1.0) * bp / np.where(b2 > 0, b2, 1.0) + gam * e
        px, py, pz = p[:, 0] + f * bx, p[:, 1] + f * by, p[:, 2]
        e1 = gam * (e + bp)
        pz2 = pz * np.cosh(yz) + e1 * np.sinh(yz)
        pt = np.hypot(px, py)
        out.append((pt, np.arcsinh(pz2 / pt), np.arctan2(py, px)))
    keep = (out[0][0] > 10.0) & (out[1][0] > 10.0) & (np.abs(out[0][1]) < 2.4) & (np.abs(out[1][1]) < 2.4)
    flip = rng.random(n) < 0.5
    q1 = np.where(flip, -1, 1)
    a = [np.where(flip, out[1][i], out[0][i])[keep] for i in range(3)]
    b = [np.where(flip, out[0][i], out[1][i])[keep] for i in range(3)]
    nk = int(keep.sum())
    gpt = np.concatenate([a[0], b[0]])
    eta = np.concatenate([a[1], b[1]]).astype(np.float32)
    phi = np.concatenate([a[2], b[2]]).astype(np.float32)
    q = np.concatenate([q1[keep], -q1[keep]]).astype(np.int8)
    W = {"n": nk, "q": q, "pt": gpt.astype(np.float32), "eta": eta, "phi": phi, "gpt": gpt,
         "center": q * (gpt / PT_REF) * 2.0e-3 * np.cos(2.0 * phi.astype(np.float64)),
         "n_q_flip": 0, "n_rpt_bad": 0}
    d = toy_response(W, rng)
    W["rpt"], W["reta"], W["rphi"] = gpt / (1.0 + d["r"]), d["eta"], d["phi"]
    return W


def toy_response(W, rng):
    """One draw of the toy response for every muon of a toy world: residual r, eta, phi."""
    m = W["gpt"].size
    wid = 0.012 + 0.006 * np.abs(W["eta"]) / 2.4 + 1.5e-4 * W["gpt"]
    core = rng.standard_normal(m)
    tail = rng.random(m) < 0.03
    return {"r": W["center"] + wid * core * np.where(tail, 3.0, 1.0),
            "eta": W["eta"].astype(np.float64) + 5.0e-4 * rng.standard_normal(m),
            "phi": W["phi"].astype(np.float64) + 3.0e-4 * rng.standard_normal(m)}


def make_aux(E, W, draws, center2n):
    """Per-event kernel draws for the five-parameter family: residual, d_eta, d_phi (n, 2, n_draw), center."""
    n, swap = E["n"], E["swap"]
    cen = pairs_of(center2n, n, swap)
    kr = np.stack([pairs_of(d["r"], n, swap) for d in draws], axis=2)
    bad = ~(kr > -1.0)
    kr = np.where(bad, cen[:, :, None], kr)
    kde = np.stack([pairs_of(d["eta"], n, swap) for d in draws], axis=2) - E["teta"][:, :, None]
    dp = np.stack([pairs_of(d["phi"], n, swap) for d in draws], axis=2) - E["tphi"][:, :, None]
    return {"kr": kr.astype(np.float32), "kde": kde.astype(np.float32),
            "kdp": (np.mod(dp + math.pi, 2.0 * math.pi) - math.pi).astype(np.float32),
            "center": cen, "n_invalid": int(np.count_nonzero(bad))}


def toy_aux(E, W, n_draw, seed):
    rng = np.random.default_rng(seed)
    return make_aux(E, W, [toy_response(W, rng) for _ in range(n_draw)], W["center"])


def toy_layer_pt(W):
    """layer_pt for a toy world, with this module's own formula."""
    r_fs = W["gpt"] / W["rpt"] - 1.0

    def f(kw):
        rp = layer_residual(r_fs, W["center"], W["q"], W["gpt"], W["eta"], W["phi"], kw)
        good = rp > -1.0
        return W["gpt"] / (1.0 + np.where(good, rp, 0.0)), good
    return f


def self_test():
    """Known answers that need no repository.  Returns {name: [value, expected, tolerance, pass]}."""
    out = {}

    def put(name, value, expected, tol):
        out[name] = [float(value), float(expected), float(tol), bool(abs(value - expected) <= tol)]

    rng = np.random.default_rng(5)
    X = rng.standard_normal((3000, 8))
    dirs = slice_dirs(8, 100)
    Xs = sorted_proj(X, dirs)
    put("swd_same", swd2_per_dir(X.copy(), Xs, dirs).max(), 0.0, 1e-20)
    sh = np.zeros(8)
    sh[2] = 0.3
    put("swd_shift", (swd2_per_dir(X + sh, Xs, dirs) / (0.09 * dirs[:, 2] ** 2)).mean(), 1.0, 1e-9)
    Xh = np.hstack([X, X[:, :1]])
    pre = prep_block(X, Xh, dirs, 500)
    e0 = eval_block(pre, X.copy(), Xh.copy())
    put("w1_same", e0["w1_sum"], 0.0, 1e-20)
    X2 = rng.standard_normal((3000, 8))
    e2 = eval_block(pre, X2, np.hstack([X2, X2[:, :1]]))
    put("mmd_null", e2["mmd"], 0.0, 0.02)
    put("energy_null", e2["energy"], 0.0, 0.05)
    e1 = eval_block(pre, X + sh, Xh + 0.1)
    put("w1_shift", e1["w1_sum"], 0.9, 1e-9)
    put("mmd_shift_positive", float(e1["mmd"] > 1e-4 and e1["energy"] > 1e-4), 1.0, 0.0)
    pt = np.array([[45.0, 45.0]])
    o = pair_obs(pt, np.zeros((1, 2)), np.array([[0.0, math.pi]]))
    put("mass_back_to_back", o["m"][0], 2.0 * math.sqrt(45.0 ** 2 + M_MU ** 2), 1e-9)
    put("ptpair_back_to_back", o["ptpair"][0], 0.0, 1e-9)
    W = toy_world(60000, 3)
    E = make_events(W)
    put("toy_n", E["n"], 47929, 0.5)
    put("toy_same_sign", E["n_same_sign"], 0, 0.5)
    put("toy_pos_first", float(np.all(pairs_of(W["q"], E["n"], E["swap"])[:, 0] > 0)), 1.0, 0.0)
    an = cand_anti(E, 0.05)
    m0 = pair_obs(E["xpt"], E["xeta"], E["xphi"])["m"]
    put("anti_mass", np.abs(pair_obs(an["pt"], an["eta"], an["phi"])["m"] / m0 - 1.0).max(), 0.0, 1e-5)
    src = shuffle_source(E, 1.0)
    p = used_p(E)
    put("shuf_is_permutation", float(np.array_equal(np.sort(src), np.arange(E["n"]))), 1.0, 0.0)
    put("shuf_stays_in_block", float(np.all(E["block"][src] == E["block"]) and np.all(E["part"][src] == E["part"])), 1.0, 0.0)
    put("shuf_moved_fraction", np.count_nonzero(src[p] != np.flatnonzero(p)) / p.sum(), 1.0, 0.01)
    sh1 = cand_shuffle(E, 1.0)
    ip0 = block_sets(E)[0][0]
    put("shuf_same_set", np.abs(np.sort(sh1["pt"][ip0, 0]) - np.sort(E["xpt"][ip0, 0])).max(), 0.0, 0.0)
    put("shuf_same_subset", np.abs(np.sort(sh1["pt"][ip0[:N_SUB], 1]) - np.sort(E["xpt"][ip0[:N_SUB], 1])).max(), 0.0, 0.0)
    put("shuf_mass_step_median", np.median(np.abs(E["tm"][src] - E["tm"])[p]), 0.0, 0.05)
    f = toy_layer_pt(W)
    pt0, good = f({})
    put("layer_zero", np.abs(pt0 / W["rpt"] - 1.0).max(), 0.0, 1e-12)
    pta, _ = f({"a": 1.0e-3})
    put("layer_a", np.median(W["gpt"] / pta - W["gpt"] / W["rpt"]), 1.0e-3, 1e-12)
    ptk, _ = f({"kappa": 0.1})
    rk, r0 = W["gpt"] / ptk - 1.0, W["gpt"] / W["rpt"] - 1.0
    put("layer_kappa", sig68(rk - W["center"]) / sig68(r0 - W["center"]), 1.1, 1e-9)
    ro = readout(E, cand_true(E), p)
    put("readout_true_width", ro["width_ratio"], 1.0, 1e-12)
    put("readout_true_disp", ro["disp"], 0.0, 1e-12)
    out["all_pass"] = bool(all(v[3] for v in out.values()))
    return out


# ----------------------------------------------------------------------------- text reports
def fmt(v, spec="%.1f"):
    return "-" if v is None else spec % v


REPORT_T = ("swd10", "swd100", "swd1000", "mmd", "energy", "w1_m", "w1_ptpair", "w1_pt_pos", "w1_pt_neg", "w1_sum")
REPORT_Z = ("med_m", "s68_m", "mcos", "msin", "med_ptpair", "s68_ptpair", "med_pt_pos", "med_pt_neg", "asym_pt")
REPORT_R = ("width_ratio", "med_shift", "corr_pm", "mass_width_ratio", "mass_shift")


CAND_COLUMNS = ("columns: t of " + " ".join(REPORT_T) + " | largest |t| of the 17 losses | z of " + " ".join(REPORT_Z)
                + " | cost ratio " + " ".join(COSTS) + " | " + " ".join(REPORT_R) + " | invalid")


def cand_line(name, r):
    """One line with the readings of one candidate (an entry of evaluate_candidates()['cands'])."""
    worst = max(((abs(v["t"]) if v["t"] is not None else 0.0), k) for k, v in r["loss"].items())
    return ("%s | t %s | max|t| %.1f (%s) | z %s | cost ratio %s | resp %s | invalid %d" % (
        name, " ".join(fmt(r["loss"][k]["t"]) for k in REPORT_T), worst[0], worst[1],
        " ".join(fmt(r["probe"][k]["z"]) for k in REPORT_Z),
        " ".join("%.4g" % r["cost"][k]["ratio"] for k in COSTS),
        " ".join("%.4f" % r["readout"][k] for k in REPORT_R), r["n_invalid"]))


def b2_report(res, J):
    """The text of B2 that goes into the closing block, built from the results only."""
    out = ["readings: %s (exact %s, power %s) %s %s %s %s %s" % (J["V"], J["V_exact"], J["V_power"], J["S"], J["M"],
                                                                 J["Y"], J["N"], J["C"]),
           "blocks %d; used P events %d; n_b min %d max %d" % (len(res["n_b"]), res["n_used"], min(res["n_b"]),
                                                              max(res["n_b"])),
           "floor mean / sd: " + "; ".join("%s %.3e / %.3e" % (k, res["floor"][k]["mean"], res["floor"][k]["sd"])
                                           for k in ("swd10", "swd100", "swd1000", "mmd", "energy", "w1_m", "w1_sum")),
           "true response: sig68 of r %.5f; " % res["readout_true"]["sig68_true"]
           + "; ".join("%s %.4e" % (k, res["cost_true"][k]) for k in COSTS),
           "probe null errors: " + "; ".join("%s %.3e" % (k, res["probe_null"][k]["se"]) for k in REPORT_Z),
           "shuffle: width_ratio %.3f mass_width_ratio %.4f cost_lnpt ratio %.1f" % (
               J["shuf_width_ratio"], J["shuf_mass_width_ratio"], J["shuf_cost_ratio"]),
           "== thresholds: smallest strength from which every larger one is seen (-: the largest is not seen)",
           "columns: " + " ".join(REPORT_T) + " | " + " ".join(REPORT_Z) + " | " + " ".join(COSTS)]
    for fam in ("A", "kappa", "c", "d", "anti", "shuf"):
        th = J["thresholds"][fam]
        out.append("%s | %s | %s | %s" % (fam, " ".join(fmt(th[k], "%.0e") for k in REPORT_T),
                                          " ".join(fmt(th[k], "%.0e") for k in REPORT_Z),
                                          " ".join(fmt(th[k], "%.0e") for k in COSTS)))
    out.append("== candidates")
    out.append(CAND_COLUMNS)
    for nm, r in res["cands"].items():
        out.append(cand_line(nm, r))
    return "\n".join(out)
