# -*- coding: utf-8 -*-
"""Does the kernel reproduce the full simulation's Z spectrum where the data exceed the model?  (probe; GPU)

Label: probe; my implementation (Fable), no second implementation.  Sandbox numbers, not results.
Why: with the model of the twelve-parameter fit (c = s = 0) the data's Z signal exceeds the model by 3.8 +- 0.7 % and
3.3 +- 0.6 % in 97-101 GeV in the two cells with mean pT above 40 GeV and mean |eta| below 1.2 (cells 4 and 9); the
low-pT cells and the low-mass side show nothing of that size (rn_z_shape, per region and cell).  The excess does not
follow the background share, and the truth line shape of our sample is not short of wings (rn_z_truth_shape: the full
simulation's generator is the narrower one).  Left: the response.  Two readings that this test separates:
  (i)  the kernel does not reproduce the full simulation it was trained on in that corner (a defect of the kernel);
  (ii) the kernel is right about the full simulation, and the data differ from the full simulation there.
The test needs no data: the full simulation's own pairs.  "Data" side = the full simulation's reconstruction of the
pairs (mass and cell from the reconstructed muons).  Model side = the kernel at theta = 0 on the GENERATED muons of
the same pairs (mass and cell from the kernel's reconstruction), 4 replicas with different seeds; once without and
once with the direction term of the rule (tp_term: the stored direction follows the momentum error).

Pairs: g3fit3.build_pool_z's selection without its cap (matched muons of caliber B', reco pT > 3.5, |reco eta| < 2.4,
exactly two such muons, opposite reconstructed charge, nMuon == 2, opposite generated charge); no cell selection at
generator level, the cell is assigned after reconstruction on both sides.  Two groups: val + test (out of sample for
the kernel; the judged one) and train (the kernel's training rows; in sample, reported for the statistics only).

Known answers
  KK0 (gates)  pairs of the val and test splits before the cuts on nMuon and generated charge: 488,819 and 490,878
               (studies/G3-r/S2_pool.json).
  KK1 (gates)  my histogram of replica 0 with the term on, summed over the window's bins, against the trusted
               engine's window sums on the same pool (count, sum m, sum m^2, total): relative difference < 1e-9.
  KK2          the two model versions differ (the switch works): some region share moves by more than 1e-4.
Predictions, written before the run (2026-12-04; probabilities mine).  R = (full simulation's share) / (kernel's
share) of a region, both normalised inside 81-101; "4 + 9" = the two cells summed; val + test; term on.
  PK1 (0.45)  R(97-101; 4 + 9) > 1.015: the kernel lacks the high wing, and the data's excess there is the kernel's.
  PK2 (0.6)   the core is reproduced: |R - 1| < 0.010 in each of 85-89, 89-93, 93-97 (4 + 9).
  PK3 (0.6)   the direction term moves no region share of 81-101 (five cells summed) by more than 0.5 %.
  PK4 (0.7)   train and val + test agree: the two R(97-101; 4 + 9) differ by less than 2 combined errors.
usage: python -B rn_z_kernel_vs_fullsim.py -> rn_z_kernel_vs_fullsim.json, .npz
"""
import glob
import json
import os
import sys
import time

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
TP = os.path.join(os.path.dirname(HERE), "2026-12-04_twelve_parameters_under_the_rule")
sys.path.insert(0, TP)
sys.path.insert(0, os.path.join(ROOT, "src"))
os.environ.setdefault("TP_MODE", "real")
import tp_build as B  # noqa: E402,F401  (sets the paths of the engines)
import torch  # noqa: E402

M_MU, MRES, NB, PER, REPS = 0.1056583745, 91.1876, 60, 48, 4
P_SIM = os.path.join(ROOT, r"D:\otus_program_data\otus_fastsim\datasets", "sim12353_muons_v1")
FIVE = (4, 8, 9, 13, 14)
REGIONS = ((76, 81), (81, 85), (85, 89), (89, 93), (93, 97), (97, 101), (101, 106))
GROUPS = ("train", "val_test")
T0 = time.time()


def tl(msg):
    print("[%4.0f s] %s" % (time.time() - T0, msg), flush=True)


def mass(pt1, eta1, phi1, pt2, eta2, phi2):
    e1 = np.sqrt(pt1 * pt1 * np.cosh(eta1) ** 2 + M_MU * M_MU)
    e2 = np.sqrt(pt2 * pt2 * np.cosh(eta2) ** 2 + M_MU * M_MU)
    return np.sqrt(np.clip(2 * M_MU * M_MU + 2 * (e1 * e2 - pt1 * pt2 * (np.cos(phi1 - phi2) + np.sinh(eta1) * np.sinh(eta2))), 0, None))


def cell_of(pt1, eta1, pt2, eta2):
    ie = np.searchsorted(np.array([0.6, 1.2, 1.8, 2.4]), 0.5 * (np.abs(eta1) + np.abs(eta2)), side="right")
    ip = np.searchsorted(np.array([5.0, 8.0, 15.0, 40.0, 200.0]), 0.5 * (pt1 + pt2), side="right")
    ok = (ie < 4) & (ip < 5) & (0.5 * (pt1 + pt2) >= 3.5)
    return np.where(ok, 5 * ie + ip, -1)


def fullsim():
    from otus_fastsim import caliber
    cols = ("event_index", "muon_index", "split", "nMuon", "gen_pt", "gen_eta", "gen_phi", "gen_charge", "reco_pt", "reco_eta", "reco_phi", "reco_charge")
    acc = {k: [] for k in cols}
    for p in sorted(glob.glob(os.path.join(P_SIM, "part-*.npz"))):
        with np.load(p) as z:
            rows = {k: z[k] for k in cols + ("dR", "pass_dxy")}
        g = caliber.mask_from_mapping(rows, "Bprime") & (rows["reco_pt"] > 3.5) & (np.abs(rows["reco_eta"]) < 2.4) & (rows["reco_charge"] != 0)
        for k in cols:
            acc[k].append(rows[k][g])
    good = {k: np.concatenate(v) for k, v in acc.items()}
    A, Bv, grp, counts = {k: [] for k in cols}, {k: [] for k in cols}, [], {}
    for code, name in ((0, "train"), (1, "val"), (2, "test")):
        mk = good["split"] == code
        rows = {k: v[mk] for k, v in good.items()}
        ev = rows["event_index"].astype(np.int64)
        order = np.lexsort((rows["muon_index"].astype(np.int64), ev))
        ev_s = ev[order]
        first = np.flatnonzero(np.r_[True, ev_s[1:] != ev_s[:-1]])
        count = np.diff(np.r_[first, ev_s.size])
        a, b = order[first[count == 2]], order[first[count == 2] + 1]
        opp = rows["reco_charge"][a].astype(np.int64) * rows["reco_charge"][b].astype(np.int64) < 0
        a, b = a[opp], b[opp]
        counts[name] = int(a.size)
        keep = (rows["nMuon"][a] == 2) & (rows["gen_charge"][a].astype(np.int64) * rows["gen_charge"][b].astype(np.int64) < 0)
        a, b = a[keep], b[keep]
        for k in cols:
            A[k].append(rows[k][a])
            Bv[k].append(rows[k][b])
        grp.append(np.full(a.size, 0 if code == 0 else 1, dtype=np.int64))
    return {k: np.concatenate(v) for k, v in A.items()}, {k: np.concatenate(v) for k, v in Bv.items()}, np.concatenate(grp), counts


def main():
    import zt_build_ref as ZB
    import tp_engine as TE
    import g3fit3_gpu as GG
    import kbackend as KB
    a, b, grp, counts = fullsim()
    n = int(grp.size)
    s2 = json.load(open(os.path.join(ROOT, "studies", "G3-r", "S2_pool.json"), encoding="utf-8"))
    ref = {k: int(s2[k]["n_pairs_all"]) for k in ("val", "test")}
    kk0 = bool(all(ref[k] == counts[k] for k in ref))
    tl("KK0 pairs: mine %s, record %s (%s); pool %d pairs (%d train, %d val + test)" % (counts, ref, "pass" if kk0 else "FAIL", n, int((grp == 0).sum()), int((grp == 1).sum())))
    out = {"label": "probe; the kernel against the full simulation's own reconstruction, Z spectrum per cell", "KK0": {"mine": counts, "record": ref, "pass": kk0}}
    OUT = os.path.join(HERE, "rn_z_kernel_vs_fullsim.json")
    if not kk0:
        json.dump(out, open(OUT, "w", encoding="utf-8"), indent=1)
        raise SystemExit("KNOWN ANSWER FAILED: stop.")
    s = KB.BL.SETUP["Z"]
    cells, nc = [int(c) for c in s["cells"]], len(s["cells"])
    # the full simulation's own reconstruction
    f8 = lambda d, k: d[k].astype(np.float64)
    mr = mass(f8(a, "reco_pt"), f8(a, "reco_eta"), f8(a, "reco_phi"), f8(b, "reco_pt"), f8(b, "reco_eta"), f8(b, "reco_phi"))
    cr = cell_of(f8(a, "reco_pt"), f8(a, "reco_eta"), f8(b, "reco_pt"), f8(b, "reco_eta"))
    edges = 60.0 + np.arange(NB + 1)
    fs = np.zeros((2, nc, NB))
    for g in (0, 1):
        for i, c in enumerate(cells):
            fs[g, i] = np.histogram(mr[(grp == g) & (cr == c)], bins=edges)[0]
    # the kernel on the generated muons of the same pairs
    two = lambda k, dt: np.concatenate([a[k], b[k]]).astype(dt)
    pool = {"n": n, "q": two("gen_charge", np.int8), "pt": two("gen_pt", np.float32), "gpt": two("gen_pt", np.float64),
            "eta": two("gen_eta", np.float32), "phi": two("gen_phi", np.float32)}
    W = {"A": np.ones(n), "ATU": np.ones(n), "gpair_pt": np.zeros(n), "gabsy": np.zeros(n)}
    TT = TE.TT
    TT.install(GG)
    TT.STATE["on"] = True
    th0 = {"k0": np.zeros(12)}
    spec = "ATU.none.all"
    trusted = ZB.E.run([(pool, W, ZB.SEED, None)], th0, {"k0": [spec]})          # also sets the engine up
    dev = GG.S["dev"]
    par0 = GG.G.par4(th0["k0"])
    P = GG.pool_to_device(pool)
    lab = torch.as_tensor(grp, device=dev)
    acc = {st: torch.zeros(REPS, 2 * nc * NB, 3, dtype=torch.float64, device=dev) for st in ("off", "on")}
    with torch.no_grad():
        for rep in range(REPS):
            seeds = [int(v) + 7919 * rep for v in ZB.SEED]
            m = GG.make_model("Z", P, np.arange(n, dtype=np.int64), seeds, n_rep=1, weights=None)
            off = 0
            for ch in m["chunks"]:
                k = int(ch["n"])
                lb = lab[off:off + k]
                for st in ("off", "on"):
                    TT.STATE["on"] = st == "on"
                    bb, ms, p1, p2 = GG.chunk_entries("Z", ch, par0)
                    ok = (bb >= 0) & (ms >= 60.0) & (ms < 120.0)
                    row = torch.div(bb, PER, rounding_mode="floor")
                    ib = torch.clamp(torch.floor(ms - 60.0).long(), 0, NB - 1)
                    flat = ((lb * nc + row) * NB + ib)[ok]
                    x = (ms - MRES)[ok]
                    A_ = acc[st][rep]
                    A_[:, 0].index_add_(0, flat, torch.ones_like(x))
                    A_[:, 1].index_add_(0, flat, x)
                    A_[:, 2].index_add_(0, flat, x * x)
                off += k
            GG.free(m)
            tl("replica %d done" % rep)
    TT.STATE["on"] = True
    H = {st: v.view(REPS, 2, nc, NB, 3).cpu().numpy() for st, v in acc.items()}
    worst = 0.0
    for i, c in enumerate(cells):
        h = H["on"][0].sum(0)[i]
        w = h[21:41]
        n_w, s1, s2_ = w[:, 0].sum(), w[:, 1].sum(), w[:, 2].sum()
        mine = (n_w, s1 + MRES * n_w, s2_ + 2 * MRES * s1 + MRES * MRES * n_w, h[:, 0].sum())
        tr = trusted[("k0", spec)][c]
        for u, v in zip(mine, (tr["n_win"], tr["sum_m"], tr["sum_m2"], tr["n_tot"])):
            worst = max(worst, abs(u / v - 1.0))
    kk1 = bool(worst < 1e-9)
    tl("KK1 largest relative difference to the trusted engine's window sums: %.2e (%s)" % (worst, "pass" if kk1 else "FAIL"))
    out["KK1"] = {"largest_relative_difference": worst, "pass": kk1}
    if not kk1:
        json.dump(out, open(OUT, "w", encoding="utf-8"), indent=1)
        raise SystemExit("KNOWN ANSWER FAILED: stop.")
    M = {st: H[st][..., 0].sum(0) for st in H}                    # (group, cell, bin), summed over the replicas
    cen = 60.5 + np.arange(NB)
    win = (cen > 81) & (cen < 101)
    idx = {c: i for i, c in enumerate(cells)}

    def ratios(num, den):
        """shares inside 81-101: full simulation over kernel; errors Poisson on both (the model has REPS replicas)."""
        res = {}
        nn, dd = num[win].sum(), den[win].sum()
        for lo, hi in REGIONS:
            mk = (cen > lo) & (cen < hi)
            r = (num[mk].sum() / nn) / (den[mk].sum() / dd)
            res["%d-%d" % (lo, hi)] = [float(r), float(r * np.sqrt(1.0 / num[mk].sum() + 1.0 / den[mk].sum()))]
        return res

    out["cells"], out["sums"] = {}, {}
    for gi, gname in enumerate(GROUPS):
        for st in ("off", "on"):
            key = "%s.%s" % (gname, st)
            out["cells"][key] = {str(c): dict(ratios(fs[gi, idx[c]], M[st][gi, idx[c]]),
                                              count_ratio_81_101=float(fs[gi, idx[c]][win].sum() / (M[st][gi, idx[c]][win].sum() / REPS)),
                                              fullsim_pairs_81_101=float(fs[gi, idx[c]][win].sum())) for c in FIVE}
            out["sums"][key] = {"4+9": ratios(fs[gi, idx[4]] + fs[gi, idx[9]], M[st][gi, idx[4]] + M[st][gi, idx[9]]),
                                "8+13": ratios(fs[gi, idx[8]] + fs[gi, idx[13]], M[st][gi, idx[8]] + M[st][gi, idx[13]]),
                                "five": ratios(sum(fs[gi, idx[c]] for c in FIVE), sum(M[st][gi, idx[c]] for c in FIVE))}
    for key in ("val_test.on", "val_test.off", "train.on"):
        for c in FIVE:
            tl("%-13s cell %2d  " % (key, c) + "  ".join("%s %+.2f+-%.2f" % (k, 100 * (v[0] - 1), 100 * v[1]) for k, v in out["cells"][key][str(c)].items() if "-" in k)
               + "   count ratio %.4f" % out["cells"][key][str(c)]["count_ratio_81_101"])
        for nm in ("4+9", "8+13", "five"):
            tl("%-13s %-7s  " % (key, nm) + "  ".join("%s %+.2f+-%.2f" % (k, 100 * (v[0] - 1), 100 * v[1]) for k, v in out["sums"][key][nm].items()))
    # the term's effect on the model's shares, five cells
    on5, off5 = sum(M["on"][:, idx[c]].sum(0) for c in FIVE), sum(M["off"][:, idx[c]].sum(0) for c in FIVE)
    term = {}
    for lo, hi in REGIONS:
        mk = (cen > lo) & (cen < hi)
        term["%d-%d" % (lo, hi)] = float((on5[mk].sum() / on5[win].sum()) / (off5[mk].sum() / off5[win].sum()) - 1.0)
    out["term_effect_on_shares_five_cells"] = term
    tl("direction term, model share on / off - 1 (five cells): " + "  ".join("%s %+.4f" % kv for kv in term.items()))
    out["KK2"] = {"largest": float(max(abs(v) for v in term.values())), "pass": bool(max(abs(v) for v in term.values()) > 1e-4)}
    vt, tr_ = out["sums"]["val_test.on"]["4+9"], out["sums"]["train.on"]["4+9"]
    out["PK1"] = {"R_97_101": vt["97-101"], "hit": bool(vt["97-101"][0] > 1.015)}
    out["PK2"] = {"R": [vt[k] for k in ("85-89", "89-93", "93-97")], "hit": bool(all(abs(vt[k][0] - 1) < 0.010 for k in ("85-89", "89-93", "93-97")))}
    inwin = [k for k in term if k not in ("76-81", "101-106")]
    out["PK3"] = {"largest_in_window": float(max(abs(term[k]) for k in inwin)), "hit": bool(max(abs(term[k]) for k in inwin) < 0.005)}
    d = abs(vt["97-101"][0] - tr_["97-101"][0]) / np.hypot(vt["97-101"][1], tr_["97-101"][1])
    out["PK4"] = {"val_test": vt["97-101"], "train": tr_["97-101"], "difference_in_errors": float(d), "hit": bool(d < 2.0)}
    out["wall_s"] = time.time() - T0
    for k in ("KK2", "PK1", "PK2", "PK3", "PK4"):
        print(k, json.dumps(out[k]), flush=True)
    np.savez(os.path.join(HERE, "rn_z_kernel_vs_fullsim.npz"), centres=cen, cells=np.array(cells), fullsim=fs, kernel_on=M["on"], kernel_off=M["off"], reps=REPS)
    json.dump(out, open(OUT, "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
