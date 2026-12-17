"""Scalar, line-by-line recomputation of a handful of pairs from the SPEC text.

Independent of the vectorised path: pure Python floats, one pair at a time.
"""
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tmrev1

ROOT = r"D:\otus_program_data\tmrev_kit\inputs"
PI = math.pi
KB = 0.011392


def look(key, gpt, aeta, tab):
    edges = tab["lever_eta_edges"]
    k = 0
    for i, e in enumerate(edges):
        if e <= aeta:
            k = i
    k = min(max(k, 0), 7)
    mean = tab["lever_mean_pt"][k]
    val = tab["lever_" + key][k]
    x = math.log(gpt)
    xs = [math.log(v) for v in mean]
    if x <= xs[0]:
        return float(val[0])
    if x >= xs[-1]:
        return float(val[-1])
    for j in range(9):
        if xs[j] <= x <= xs[j + 1]:
            t = (x - xs[j]) / (xs[j + 1] - xs[j])
            return float(val[j] + t * (val[j + 1] - val[j]))
    raise RuntimeError


def compute_scalar(d, i, tab, ipair_lut, mass_edges, pair_pt_edges):
    n = d["cdphi"].shape[0]
    pos1 = bool(d["pos1"][i])
    # indices of muon1 and muon2 in the stored arrays
    i1, i2 = i, n + i
    ip = i1 if pos1 else i2          # positive muon
    ineg = i2 if pos1 else i1        # negative muon
    out = {}
    for var in ("N", "Nnp", "B"):
        res = {}
        pt_p = float(np.float64(d["pt"][ip]))
        pt_n = float(np.float64(d["pt"][ineg]))
        gpt_p = float(d["gpt"][ip])
        gpt_n = float(d["gpt"][ineg])
        eta_p = float(np.float64(d["eta"][ip]))
        eta_n = float(np.float64(d["eta"][ineg]))
        phi_p = float(np.float64(d["phi"][ip]))
        phi_n = float(np.float64(d["phi"][ineg]))
        r_p = float(d["r"][ip])
        r_n = float(d["r"][ineg])
        c_p = float(d["center"][ip])
        c_n = float(d["center"][ineg])
        etar_p = float(d["eta_r"][ip])
        etar_n = float(d["eta_r"][ineg])
        cdphi = float(d["cdphi"][i])
        w = float(d["w"][i])

        def corr_and_fields(pt, eta, phi, q):
            grp = 0
            for e in tab["group_edges"]:
                if e <= abs(eta):
                    grp += 1
            iscorr = grp < 4
            row = int((eta + 2.4) * (48 / 4.8))
            row = min(max(row, 0), 47)
            col = int((phi + PI) * (96 / (2.0 * PI)))
            col = min(max(col, 0), 95)
            cell = row * 96 + col
            x = tab["fields"]
            E = float(x[cell])
            O = float(x[4608 + cell])
            K = float(x[9216 + row])
            L = float(x[9264 + row])
            fo = q * pt / 45.0
            ipt = 1.0 / pt
            return iscorr, row, col, E, O, K, L, fo, ipt

        cp, rowp, colp, Ep, Op, Kp, Lp, fop, iptp = corr_and_fields(pt_p, eta_p, phi_p, 1.0)
        cn, rown, coln, En, On, Kn, Ln, fon, iptn = corr_and_fields(pt_n, eta_n, phi_n, -1.0)
        if var == "B":
            rcor_p, rcor_n = r_p, r_n
            cosd = cdphi
        else:
            if cp:
                rcor_p = c_p + (1 + Kp) * (r_p - c_p) + Ep + fop * Op - Lp * iptp
                drv_p = (r_p - c_p) * (1 + Kp)
            else:
                rcor_p = r_p
                drv_p = r_p - c_p
            if cn:
                rcor_n = c_n + (1 + Kn) * (r_n - c_n) + En + fon * On - Ln * iptn
                drv_n = (r_n - c_n) * (1 + Kn)
            else:
                rcor_n = r_n
                drv_n = r_n - c_n
            rp_p = look("r_p_cm", gpt_p, abs(eta_p), tab)
            rp_n = look("r_p_cm", gpt_n, abs(eta_n), tab)
            lev_p = KB * rp_p / gpt_p
            lev_n = KB * rp_n / gpt_n
            dl = (-1.0 * lev_n * drv_n) - (1.0 * lev_p * drv_p)
            d_gen = ((phi_n - phi_p + PI) % (2 * PI)) - PI
            sgn = 1.0 if d_gen >= 0 else -1.0
            d_rec = sgn * math.acos(min(max(cdphi, -1.0), 1.0))
            sd_p = look("sigma_dphi_independent", gpt_p, abs(eta_p), tab)
            sd_n = look("sigma_dphi_independent", gpt_n, abs(eta_n), tab)
            sr_p = look("sigma_rel_pt", gpt_p, abs(eta_p), tab)
            sr_n = look("sigma_rel_pt", gpt_n, abs(eta_n), tab)
            rp_p2 = look("r_p_cm", gpt_p, abs(eta_p), tab)
            rp_n2 = look("r_p_cm", gpt_n, abs(eta_n), tab)
            ind = sd_p ** 2 + sd_n ** 2
            cor = (KB * rp_p2 * sr_p / gpt_p) ** 2 + (KB * rp_n2 * sr_n / gpt_n) ** 2
            f_pair = math.sqrt(ind / (ind + cor))
            a = d_gen + f_pair * (d_rec - d_gen)
            cosd = math.cos(a) * math.cos(dl) - math.sin(a) * math.sin(dl)

        good_p = (r_p > -1.5) and (rcor_p > -1.0)
        good_n = (r_n > -1.5) and (rcor_n > -1.0)
        good = good_p and good_n
        ptc_p = gpt_p / (1 + (rcor_p if good_p else 0.0))
        ptc_n = gpt_n / (1 + (rcor_n if good_n else 0.0))
        mm = float(tab["m_mu"]) ** 2
        e_p = math.sqrt(ptc_p ** 2 * math.cosh(etar_p) ** 2 + mm)
        e_n = math.sqrt(ptc_n ** 2 * math.cosh(etar_n) ** 2 + mm)
        mass = math.sqrt(max(2 * mm + 2 * (e_p * e_n - ptc_p * ptc_n * (
            cosd + math.sinh(etar_p) * math.sinh(etar_n))), 0.0))
        pbar = (ptc_p + ptc_n) / 2
        abar = (abs(etar_p) + abs(etar_n)) / 2
        ce = tab["cell_eta_edges"]
        cpt = tab["cell_pt_edges"]
        valid = (ptc_p > float(tab["pt_min"]) and ptc_n > float(tab["pt_min"])
                 and abs(etar_p) < float(tab["eta_max"]) and abs(etar_n) < float(tab["eta_max"])
                 and abar >= ce[0] and abar < ce[-1] and pbar >= cpt[0] and pbar < cpt[-1])
        ieta = int(np.searchsorted(ce, abar, side="right")) - 1
        iptb = int(np.searchsorted(cpt, pbar, side="right")) - 1
        cell = ieta * int(tab["n_pt_classes"]) + iptb if valid else None
        row = -1
        if cell is not None:
            for k, c in enumerate(tab["cells"]):
                if int(c) == cell:
                    row = k
        b = row if (good and row >= 0) else -1
        if var == "N":
            dpos = 1 if d_gen >= 0 else 0
            col_i = b if b >= 0 else -1
            wt = w * float(tab["pass_table"][dpos, col_i])
        else:
            wt = w
        sel = (b >= 0 and mass >= mass_edges[0] and mass < mass_edges[-1]
               and min(ptc_p, ptc_n) >= float(tab["steps"][0])
               and max(ptc_p, ptc_n) >= float(tab["steps"][1]))
        ptp = math.sqrt(max(ptc_p ** 2 + ptc_n ** 2 + 2 * ptc_p * ptc_n * cosd, 0.0))
        res = dict(b=b, mass=mass, ptp=ptp, wt=wt, sel=bool(sel), good=bool(good),
                   ptc_p=ptc_p, ptc_n=ptc_n, cosd=cosd)
        out[var] = res
    return out


def main():
    line = sys.argv[1]
    ld = os.path.join(ROOT, line)
    tab = tmrev1.load_tables(ld)
    m = json.load(open(os.path.join(ld, "manifest.json")))
    pf = m["parts"][0]["file"]
    r = tmrev1.compute_part(ld, pf, tab, {"collect": True, "collect_var": "B"})
    pb = r["pairs"]
    rn = tmrev1.compute_part(ld, pf, tab, {"collect": True, "collect_var": "N"})
    pn = rn["pairs"]
    d = np.load(os.path.join(ld, pf))
    mass_edges = tab["mass_edges"]
    pair_pt_edges = tab["pair_pt_edges"]
    idx = [0, 1, 12345, 777777, 999999]
    worst = {}
    for i in idx:
        got = compute_scalar(d, i, tab, None, mass_edges, pair_pt_edges)
        for var in ("B", "N"):
            ref = pb if var == "B" else pn
            for key in ("b", "mass", "ptp", "wt"):
                v_ours = float(ref[key][i])
                v_sc = float(got[var][key])
                rel = abs(v_ours - v_sc) / max(abs(v_ours), abs(v_sc), 1e-300)
                worst[(var, key)] = max(worst.get((var, key), 0.0), rel)
            assert int(pb["b"][i]) == int(got[var]["b"]) if var == "B" else True
            assert bool(pb["sel"][i]) == bool(got[var]["sel"]) if var == "B" else True
    print(line, "scalar vs vector, worst relative differences over 5 pairs:")
    for k in sorted(worst):
        print("  ", k, "%.3e" % worst[k])
    print("  ok" if max(worst.values()) < 1e-13 else "  CHECK: difference above 1e-13")


if __name__ == "__main__":
    main()
