import os, json, time
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np
from hd import *

OUT = r"C:\Users\AhrixMarin\Desktop\otus_program\studies\HDREV2"


def load(stem, tag):
    z = np.load(os.path.join(OUT, "A_%s_%s.npz" % (stem, tag)))
    d = {k: z[k] for k in z.files}
    return d


def f64(d, k):
    return d[k].astype(np.float64)


def prep(d):
    p = {k: f64(d, k) for k in ["pt1", "eta1", "phi1", "pt2", "eta2", "phi2", "dxy1", "dxy2", "dxyErr1", "dxyErr2"]}
    p["m"] = d["m"]
    p["q1"] = d["q1"].astype(np.float64)
    p["cell"] = cell_of(p["pt1"], p["eta1"], p["pt2"], p["eta2"])
    p["steps"] = steps_of(p["pt1"], p["pt2"])
    p["valid"] = valid_of(p["dxy1"], p["dxy2"], p["dxyErr1"], p["dxyErr2"])
    p["ptp"] = ptpair(p["pt1"], p["phi1"], p["pt2"], p["phi2"])
    return p


def main():
    t0 = time.time()
    H = {}
    for reg in ["Jpsi", "psi2S"]:
        for s in ["os", "ss", "os_all", "ss_all"]:
            H[reg + "_" + s] = new_hist(reg)
    hc = {}
    chk = {"nmask": {}, "cross": {}, "L": {}, "dphi": {}, "sums": {}}
    # keep masks for direct counts
    direct = {}
    tB = 0.0
    Lpos = Lneg = 0
    dphi_all = []
    cross = 0
    for tag in "BC":
        hc[tag] = {}
        # ---- charm_os
        p = prep(load("charm_os", tag))
        t1 = time.time()
        dp = decay_point(p["pt1"], p["phi1"], p["pt2"], p["phi2"], p["q1"],
                         p["dxy1"], p["dxy2"], p["dxyErr1"], p["dxyErr2"], p["eta1"], p["eta2"], p["m"])
        tB += time.time() - t1
        assert not np.any((p["dxy1"] == -999) & dp["valid"]) and not np.any((p["dxy2"] == -999) & dp["valid"])
        inon = np.isin(p["cell"], ONIA)
        base = p["steps"] & inon
        hc[tag]["charm_os"] = {"steps_in_onia_cell": int(base.sum()), "valid": int((base & dp["valid"]).sum()),
                               "ok": int((base & dp["ok"]).sum())}
        for reg in ["Jpsi", "psi2S"]:
            fill_hist(H[reg + "_os"], reg, ONIA, p["steps"] & dp["valid"], p["cell"], dp["ptv"], dp["mc"])
            fill_hist(H[reg + "_os_all"], reg, ONIA, p["steps"], p["cell"], p["ptp"], p["m"])
            lo, hi, _ = REG[reg]
            direct.setdefault(reg + "_os", 0)
            direct[reg + "_os"] += int((base & dp["valid"] & (dp["mc"] >= lo) & (dp["mc"] < hi)).sum())
            direct.setdefault(reg + "_os_all", 0)
            direct[reg + "_os_all"] += int((base & (p["m"] >= lo) & (p["m"] < hi)).sum())
        # check 4
        sel = base & dp["valid"] & dp["ok"]
        for b in (2.70, 3.50):
            cross += int((sel & ((p["m"] >= b) != (dp["mc"] >= b))).sum())
        # check 5
        okk = p["steps"] & dp["ok"]
        ux = dp["px"][okk] / dp["ptp"][okk]; uy = dp["py"][okk] / dp["ptp"][okk]
        L = dp["vx"][okk] * ux + dp["vy"][okk] * uy
        Lpos += int((L > 0.5).sum()); Lneg += int((L < -0.5).sum())
        # check 6
        o = dp["ok"]
        chk["L"].setdefault("phi_in_range", True)
        for k in ("phi1v", "phi2v"):
            chk["L"]["phi_in_range"] &= bool(np.all((dp[k][o] >= -PI) & (dp[k][o] < PI)))
        d1 = wrap(dp["phi1v"][o] - p["phi1"][o]); d2 = wrap(dp["phi2v"][o] - p["phi2"][o])
        dphi_all.append(np.concatenate([np.abs(d1) < 0.5, np.abs(d2) < 0.5]))
        # per-pair: both muons
        chk["dphi"].setdefault("pair_frac_parts", []).append((int(((np.abs(d1) < 0.5) & (np.abs(d2) < 0.5)).sum()), int(o.sum()),
                                                                int((np.abs(d1) < 0.5).sum()), int((np.abs(d2) < 0.5).sum())))
        # sign-check also for not-ok: angles equal stored exactly
        chk["L"].setdefault("notok_unchanged", True)
        chk["L"]["notok_unchanged"] &= bool(np.all(dp["phi1v"][~o] == p["phi1"][~o]) and np.all(dp["mc"][~o] == p["m"][~o]))
        del p, dp
        # ---- charm_ss
        p = prep(load("charm_ss", tag))
        inon = np.isin(p["cell"], ONIA)
        base = p["steps"] & inon
        hc[tag]["charm_ss"] = {"steps_in_onia_cell": int(base.sum()), "valid": int((base & p["valid"]).sum())}
        for reg in ["Jpsi", "psi2S"]:
            fill_hist(H[reg + "_ss"], reg, ONIA, p["steps"] & p["valid"], p["cell"], p["ptp"], p["m"])
            fill_hist(H[reg + "_ss_all"], reg, ONIA, p["steps"], p["cell"], p["ptp"], p["m"])
            lo, hi, _ = REG[reg]
            direct[reg + "_ss"] = direct.get(reg + "_ss", 0) + int((base & p["valid"] & (p["m"] >= lo) & (p["m"] < hi)).sum())
            direct[reg + "_ss_all"] = direct.get(reg + "_ss_all", 0) + int((base & (p["m"] >= lo) & (p["m"] < hi)).sum())
        del p
        print("charm", tag, "%.0fs" % (time.time() - t0), flush=True)
    np.savez(os.path.join(OUT, "C_charm.npz"), **H)
    json.dump(hc, open(os.path.join(OUT, "H_counts.json"), "w"), indent=1)
    tC = time.time() - t0
    t0 = time.time()
    # ---- D
    D = {}
    dd = {}
    for reg, cells in [("Ups", ONIA), ("Z", ZC)]:
        for s in ["os", "ss"]:
            for v in ["all", "glob"]:
                D["%s_%s_%s" % (reg, s, v)] = new_hist(reg)
    for tag in "BC":
        for stem, reg, cells, stepsflag in [("ups_os", "Ups", ONIA, True), ("ups_ss", "Ups", ONIA, True), ("z", "Z", ZC, False)]:
            raw = load(stem, tag)
            p = prep(raw)
            if stem == "z":
                signs = [("os", raw["os"]), ("ss", ~raw["os"])]
            else:
                signs = [(stem.split("_")[1], np.ones(p["m"].size, bool))]
            for sname, sm in signs:
                base = sm.copy()
                if stepsflag:
                    base &= p["steps"]
                fill_hist(D["%s_%s_all" % (reg, sname)], reg, cells, base, p["cell"], p["ptp"], p["m"])
                fill_hist(D["%s_%s_glob" % (reg, sname)], reg, cells, base & p["valid"], p["cell"], p["ptp"], p["m"])
                lo, hi, _ = REG[reg]
                inc = np.isin(p["cell"], np.array(cells)) & (p["m"] >= lo) & (p["m"] < hi)
                for v, extra in [("all", base), ("glob", base & p["valid"])]:
                    key = "%s_%s_%s" % (reg, sname, v)
                    dd[key] = dd.get(key, 0) + int((extra & inc).sum())
            del p, raw
        print("D", tag, flush=True)
    np.savez(os.path.join(OUT, "D_ups_z.npz"), **D)
    tD = time.time() - t0
    # ---- self checks
    out = {}
    allh = {**H, **D}
    cellsets = {k: (ONIA if (k.startswith("Jpsi") or k.startswith("psi2S") or k.startswith("Ups")) else ZC) for k in allh}
    out["6.1_nonneg_integer"] = {k: bool(np.all(h >= 0) and np.all(h == np.round(h))) for k, h in allh.items()}
    out["6.1_outside_cells_zero"] = {k: float(np.delete(h, list(cellsets[k]), axis=0).sum()) for k, h in allh.items()}
    out["6.2_glob_le_all"] = {k: bool(np.all(D[k + "_glob"] <= D[k + "_all"])) for k in ["Ups_os", "Ups_ss", "Z_os", "Z_ss"]}
    out["6.3_hist_sum_vs_direct"] = {k: (int(allh[k].sum()), direct.get(k, dd.get(k))) for k in allh}
    out["6.3_match"] = {k: int(allh[k].sum()) == direct.get(k, dd.get(k)) for k in allh}
    out["6.4_sums"] = {k: int(H[k].sum()) for k in ["Jpsi_os", "Jpsi_os_all", "psi2S_os", "psi2S_os_all"]}
    out["6.4_cross_pairs"] = cross
    out["6.5_Lpos_Lneg_ratio"] = (Lpos, Lneg, Lpos / max(Lneg, 1))
    out["6.6_phi_in_range"] = chk["L"]["phi_in_range"]
    out["6.6_notok_unchanged"] = chk["L"]["notok_unchanged"]
    a = np.concatenate(dphi_all)
    out["6.6_frac_muon_dphi_lt_0.5"] = float(a.mean())
    out["6.6_pair_parts"] = chk["dphi"]["pair_frac_parts"]
    out["6.7_assert"] = "passed"
    out["time_B_decay_point_s"] = tB
    out["time_C_s"] = tC
    out["time_D_s"] = tD
    json.dump(out, open(os.path.join(OUT, "checkCD.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
