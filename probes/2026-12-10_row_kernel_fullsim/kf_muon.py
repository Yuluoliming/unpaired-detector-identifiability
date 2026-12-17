# -*- coding: utf-8 -*-
"""Part A: per muon, the full simulation's momentum residual against the kernel's draws (probe).  DESIGN.md, part A.

Muons: rows of the sample's splits with caliber B', reco pT > 3.5 GeV, |reco eta| < 2.4, reco charge != 0 (the muon
definition of g3fit3.build_pool_z), generated pT in [3.5, 200) GeV and |generated eta| < 2.4, reconstructed charge
equal to the generated one (the others are counted).
Kernel: the frozen kernel of the engine with its simulated map ON, called directly, kernel(q, pt, eta, phi, z) with
three standard normals per muon; 4 draws for the comparison (seeds SEED0 + 100 .. 103) and a fifth (SEED0 + 104)
for the known answers.  No rotation, no reflection: each muon keeps its generated direction.
Residual r = pT_gen / pT_reco - 1.

Bins: 8 of generated eta (width 0.6) x 7 of generated pT (edges 3.5, 8, 13, 20, 30, 40, 50, 70 GeV) x charge;
used with at least 2,000 muons.  Per bin: median and sigma_68 (half the 15.865 %-84.135 % interval) of the full
simulation and of the kernel's four draws pooled;
    shift = median(fs) - median(kernel) ; stretch = sigma_68(fs) / sigma_68(kernel) - 1 ;
    tails = fraction below / above median(kernel) -+ 2.5 sigma_68(kernel), full simulation over kernel.
Errors: bootstrap over the muons of the bin, 100 resamples (amended 2026-12-10 after the first run, whose ten-fold
jackknife errors were too noisy for medians; see DESIGN.md).  Summaries are weighted by the muon counts.

Known answers (DESIGN.md, amended): KA1' null (fifth draw in place of the full simulation), KA2' injection (fifth draw
stretched by 1.02 about the kernel's median of the bin and shifted by 2e-4), KA3 rows read per split equal the manifest.

usage: [KF_SMOKE=1] [KF_SAMPLE=vt|all] [KF_DEVICE=cpu|cuda] python -B kf_muon.py -> kf_muon<TAG>.json
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import kf_common as C  # noqa: E402

DEVICE = os.environ.get("KF_DEVICE", "cpu")
if DEVICE == "cpu":
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
sys.path.insert(0, os.path.join(C.PROBES, "2026-12-03_phi_binning"))
import fine_engine as FE  # noqa: E402,F401   (sets sys.path for g3fit3_gpu)
import torch  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
PT_EDGES = np.array([3.5, 8.0, 13.0, 20.0, 30.0, 40.0, 50.0, 70.0])
NE, NPT, NF, NDRAW, MIN_N = 8, 7, 10, 4, 2000
QLO, QHI = 0.15865525393145707, 0.8413447460685429
JPSI, ZPT = (1, 2, 3), (4, 5, 6)
INJ = (2e-4, 0.02)


def q3(a):
    lo, md, hi = np.quantile(a, [QLO, 0.5, QHI])
    return md, 0.5 * (hi - lo)


NBOOT = 100


def bin_readings(rfs, rk, rng):
    """rfs [n], rk [n, NDRAW] -> dict of (value, bootstrap error).  A muon is resampled with its kernel draws."""
    mk, sk = q3(rk.reshape(-1))
    lo, hi = mk - 2.5 * sk, mk + 2.5 * sk

    def stat(a, b):
        ma, sa = q3(a)
        mb, sb = q3(b)
        return (ma - mb, sa / sb - 1.0, np.mean(a < lo) / max(np.mean(b < lo), 1e-12), np.mean(a > hi) / max(np.mean(b > hi), 1e-12))

    full = stat(rfs, rk.reshape(-1))
    n = rfs.size
    bs = np.empty((NBOOT, 4))
    for k in range(NBOOT):
        i = rng.integers(0, n, n)
        bs[k] = stat(rfs[i], rk[i].reshape(-1))
    sd = bs.std(axis=0, ddof=1)
    out = {name: (float(full[j]), float(sd[j])) for j, name in enumerate(("shift", "stretch", "tail_lo", "tail_hi"))}
    out.update({"median_kernel": float(mk), "sigma68_kernel": float(sk), "sigma68_fs": float(q3(rfs)[1])})
    return out


def table(r_fs, r_k, fold, ib, pt, inject=None):
    """Readings of every used bin.  inject: (shift, stretch) applied to r_fs about the kernel's median of the bin."""
    rows = {}
    order = np.argsort(ib, kind="stable")
    bounds = np.searchsorted(ib[order], np.arange(NE * NPT * 2 + 1))
    for b in range(NE * NPT * 2):
        idx = order[bounds[b]:bounds[b + 1]]
        if idx.size < MIN_N:
            continue
        a = r_fs[idx]
        if inject is not None:
            med = np.median(r_k[idx].reshape(-1))
            a = med + (1.0 + inject[1]) * (a - med) + inject[0]
        rd = bin_readings(a, r_k[idx], np.random.default_rng(C.SEED0 + 200 + b))
        rd.update({"n": int(idx.size), "mean_pt": float(pt[idx].mean())})
        rows[b] = rd
    return rows


def wmean(vals, errs, counts):
    """Count-weighted mean and its propagated error."""
    v, e, w = np.asarray(vals, dtype=np.float64), np.asarray(errs, dtype=np.float64), np.asarray(counts, dtype=np.float64)
    if v.size == 0:
        return None
    return [float(np.sum(w * v) / np.sum(w)), float(np.sqrt(np.sum((w * e) ** 2)) / np.sum(w))]


def summaries(rows):
    """Per eta bin (and over all eta) for the pT bins of the J/psi muons and of the Z muons: stretch, E-like, O-like."""
    out = {}
    for name, pts in (("jpsi_8_30", JPSI), ("z_30_70", ZPT)):
        per_eta, alls = [], {k: ([], [], []) for k in ("stretch", "E", "O")}
        for ie in range(NE):
            acc = {k: ([], [], []) for k in ("stretch", "E", "O")}
            for ip in pts:
                bp, bn = (ie * NPT + ip) * 2 + 1, (ie * NPT + ip) * 2
                for b in (bp, bn):
                    if b in rows:
                        for j, v in enumerate((rows[b]["stretch"][0], rows[b]["stretch"][1], rows[b]["n"])):
                            acc["stretch"][j].append(v)
                if bp in rows and bn in rows:
                    sp, sn = rows[bp]["shift"], rows[bn]["shift"]
                    err = 0.5 * np.hypot(sp[1], sn[1])
                    x = 0.5 * (rows[bp]["mean_pt"] + rows[bn]["mean_pt"]) / 45.0
                    cnt = rows[bp]["n"] + rows[bn]["n"]
                    for j, v in enumerate((0.5 * (sp[0] + sn[0]), err, cnt)):
                        acc["E"][j].append(v)
                    for j, v in enumerate((0.5 * (sp[0] - sn[0]) / x, err / x, cnt)):
                        acc["O"][j].append(v)
            per_eta.append({k: wmean(*acc[k]) for k in acc})
            for k in acc:
                for j in range(3):
                    alls[k][j].extend(acc[k][j])
        out[name] = {"per_eta_bin": per_eta, "all_eta": {k: wmean(*alls[k]) for k in alls}}
    return out


def main():
    t0 = time.time()
    import g3fit3_gpu as GG
    GG.setup(device=DEVICE)
    kern, dev = GG.S["kernel"], GG.S["dev"]
    good, nread = C.good_muons()
    man = json.load(open(os.path.join(C.SIM, "manifest.json"), encoding="utf-8"))
    sel = C.in_range(good["gen_pt"], good["gen_eta"])
    same_q = good["reco_charge"] == good["gen_charge"]
    use = sel & same_q
    g = {k: v[use] for k, v in good.items()}
    N = int(use.sum())
    rep = {"label": "probe; per muon, the full simulation's residual against the kernel's draws; simulation only", "sample": C.SAMPLE, "smoke": C.SMOKE,
           "device": DEVICE, "rows_read_per_split": nread, "good_muons": int(use.size), "outside_the_kernel_range": int((~sel).sum()),
           "reco_charge_differs": int((sel & ~same_q).sum()), "muons_used": N, "pt_edges": PT_EDGES.tolist(), "min_muons_per_bin": MIN_N,
           "draws": NDRAW, "seeds": [C.SEED0 + 100 + k for k in range(NDRAW + 1)], "tests": {}}
    by = man.get("n_rows_by_split", {})
    ka3 = {str(s): [int(nread[int(s)]), by.get(str(s), by.get({0: "train", 1: "val", 2: "test"}[int(s)]))] for s in C.SPLITS}
    rep["tests"]["KA3"] = {"read_and_manifest": ka3, "manifest_keys": list(by.keys()) if isinstance(by, dict) else None,
                           "pass": (None if C.SMOKE else bool(all(v[1] is not None and int(v[0]) == int(v[1]) for v in ka3.values())))}
    print("KA3: " + json.dumps(rep["tests"]["KA3"]), flush=True)

    gpt = g["gen_pt"].astype(np.float64)
    q = torch.as_tensor(g["gen_charge"].astype(np.int8), device=dev)
    pt = torch.as_tensor(g["gen_pt"].astype(np.float32), device=dev)
    eta = torch.as_tensor(g["gen_eta"].astype(np.float32), device=dev)
    phi = torch.as_tensor(g["gen_phi"].astype(np.float32), device=dev)
    r_k = np.empty((N, NDRAW + 1))
    STEP = 1_000_000
    for k in range(NDRAW + 1):
        tz = np.random.default_rng(C.SEED0 + 100 + k).standard_normal((N, 3)).astype(np.float32)
        with torch.no_grad():
            for a in range(0, N, STEP):
                sl = slice(a, min(a + STEP, N))
                o = kern(q[sl], pt[sl], eta[sl], phi[sl], torch.as_tensor(tz[sl], device=dev))
                ptk = o["pt_reco"].to(torch.float64).cpu().numpy()
                r_k[sl, k] = np.where(ptk > 0.0, gpt[sl] / np.where(ptk > 0.0, ptk, 1.0) - 1.0, np.nan)
        print("draw %d   (%.0f s)" % (k, time.time() - t0), flush=True)
    r_fs = gpt / g["reco_pt"].astype(np.float64) - 1.0
    okk = np.isfinite(r_k).all(axis=1)
    rep["muons_with_a_failed_kernel_draw"] = int((~okk).sum())
    ie = np.clip(np.floor((g["gen_eta"] + 2.4) / 0.6).astype(np.int64), 0, NE - 1)
    ip = np.searchsorted(PT_EDGES, g["gen_pt"], side="right") - 1
    inb = okk & (ip >= 0) & (ip < NPT)
    ib = np.where(inb, (ie * NPT + ip) * 2 + (g["gen_charge"] > 0), NE * NPT * 2 + 5)
    fold = g["event_index"].astype(np.int64) % NF
    keep = inb
    args = (fold[keep], ib[keep], gpt[keep])
    T = {"full_simulation": table(r_fs[keep], r_k[keep][:, :NDRAW], *args),
         "null": table(r_k[keep][:, NDRAW], r_k[keep][:, :NDRAW], *args),
         "injection": table(r_k[keep][:, NDRAW], r_k[keep][:, :NDRAW], *args, inject=INJ)}
    print("tables   (%.0f s)" % (time.time() - t0), flush=True)
    rep["bins_used"] = len(T["full_simulation"])
    # ---- known answers (the amended ones of DESIGN.md; the first run's are in kf_muon<TAG>_first_run.json)
    z = lambda rows, key, off=0.0: np.array([(r[key][0] - off) / r[key][1] for r in rows.values()])
    cm = lambda rows, key, off=0.0: wmean([r[key][0] - off for r in rows.values()], [r[key][1] for r in rows.values()], [r["n"] for r in rows.values()])
    zs, zt = z(T["null"], "shift"), z(T["null"], "stretch")
    ns, nt = cm(T["null"], "shift"), cm(T["null"], "stretch")
    big = float(max(np.abs(zs).max(), np.abs(zt).max()))
    rep["tests"]["KA1p"] = {"mean_z2_shift": float(np.mean(zs ** 2)), "mean_z2_stretch": float(np.mean(zt ** 2)), "largest_abs_z": big,
                            "count_weighted_mean_shift": ns, "count_weighted_mean_stretch": nt,
                            "pass": bool(0.70 <= np.mean(zs ** 2) <= 1.30 and 0.70 <= np.mean(zt ** 2) <= 1.30 and big < 4.5
                                         and abs(ns[0]) < 3.0 * ns[1] and abs(nt[0]) < 3.0 * nt[1])}
    ms, mt = cm(T["injection"], "shift", INJ[0]), cm(T["injection"], "stretch", INJ[1])
    rep["tests"]["KA2p"] = {"mean_shift_minus_injected": ms, "mean_stretch_minus_injected": mt,
                            "pass": bool(abs(ms[0]) < 3.0 * ms[1] and abs(mt[0]) < 3.0 * mt[1] and ms[1] < 2e-5 and mt[1] < 2e-3)}
    for k in ("KA1p", "KA2p"):
        print("%s: %s" % (k, json.dumps(rep["tests"][k])), flush=True)
    rep["summaries"] = {name: summaries(rows) for name, rows in T.items()}
    rep["tables"] = {name: {str(b): r for b, r in rows.items()} for name, rows in T.items()}
    rep["bin_index"] = "bin = (eta_bin * 7 + pt_bin) * 2 + (charge > 0)"
    rep["wall_s"] = time.time() - t0
    json.dump(rep, open(os.path.join(HERE, "kf_muon%s.json" % C.TAG), "w", encoding="utf-8"), indent=1)
    s = rep["summaries"]["full_simulation"]
    for name in ("jpsi_8_30", "z_30_70"):
        a = s[name]["all_eta"]
        print("%-10s all eta: stretch %+.4f +- %.4f ; E-like %+.2e +- %.1e ; O-like %+.2e +- %.1e" % (name, a["stretch"][0], a["stretch"][1], a["E"][0], a["E"][1], a["O"][0], a["O"][1]), flush=True)
        print("   stretch per eta bin: " + " ".join("%+.4f" % (v["stretch"][0] if v["stretch"] else float("nan")) for v in s[name]["per_eta_bin"]), flush=True)
        print("   E-like  per eta bin: " + " ".join("%+.2e" % (v["E"][0] if v["E"] else float("nan")) for v in s[name]["per_eta_bin"]), flush=True)
    print("done   (%.0f s)" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
