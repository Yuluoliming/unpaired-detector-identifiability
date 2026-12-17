import sys, os, json, glob, time
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")

PI = np.pi


def load_tables(path):
    z = np.load(path)
    T = {k: z[k] for k in z.files}
    for k in ("kb_gev_per_cm", "pt_min", "eta_max", "m_mu"):
        T[k] = float(T[k])
    T["n_pt_classes"] = int(T["n_pt_classes"])
    return T


def split(x, n, pos1):
    return np.where(pos1, x[:n], x[n:]), np.where(pos1, x[n:], x[:n])


def look(T, key, gpt, aeta):
    k = np.clip(np.searchsorted(T["lever_eta_edges"], aeta, side="right") - 1, 0, 7)
    out = np.empty(gpt.shape, dtype=np.float64)
    lg = np.log(gpt)
    for c in range(8):
        m = k == c
        if m.any():
            out[m] = np.interp(lg[m], np.log(T["lever_mean_pt"][c]), T[key][c])
    return out


def kin(T, P, variant, fields, dir_off=False, want_extra=False):
    """variant 'N' (corrected, N and Nnp share) or 'B'. Returns dict of per-pair arrays."""
    n = len(P["w"])
    pos1 = P["pos1"]
    g = {}
    for nm in ("pt", "eta", "phi", "r", "center", "eta_r", "gpt"):
        x = P[nm].astype(np.float64)
        g[nm] = split(x, n, pos1)
    pt_p, pt_n = g["pt"]; eta_p, eta_n = g["eta"]; phi_p, phi_n = g["phi"]
    r_p, r_n = g["r"]; c_p, c_n = g["center"]; er_p, er_n = g["eta_r"]; gpt_p, gpt_n = g["gpt"]
    cdphi = P["cdphi"]
    KB = T["kb_gev_per_cm"]
    d_gen = ((phi_n - phi_p + PI) % (2 * PI)) - PI
    out = {"d_gen": d_gen}
    if variant == "B":
        rcor_p, rcor_n = r_p, r_n
        cosd = cdphi
    else:
        x = fields
        rc = []
        drive = []
        # lever arms
        rp = {}; sd = {}; sr = {}; lev = {}
        for s, (gpt, eta) in (("p", (gpt_p, eta_p)), ("n", (gpt_n, eta_n))):
            ae = np.abs(eta)
            rp[s] = look(T, "lever_r_p_cm", gpt, ae)
            sd[s] = look(T, "lever_sigma_dphi_independent", gpt, ae)
            sr[s] = look(T, "lever_sigma_rel_pt", gpt, ae)
            lev[s] = KB * rp[s] / gpt
        ind = sd["p"] ** 2 + sd["n"] ** 2
        cor = (KB * rp["p"] * sr["p"] / gpt_p) ** 2 + (KB * rp["n"] * sr["n"] / gpt_n) ** 2
        f_pair = np.sqrt(ind / (ind + cor))
        rot = {}
        res = {}
        for s, q, pt, eta, phi, r, cen, gpt in (("p", 1.0, pt_p, eta_p, phi_p, r_p, c_p, gpt_p),
                                                 ("n", -1.0, pt_n, eta_n, phi_n, r_n, c_n, gpt_n)):
            ae = np.abs(eta)
            grp = np.searchsorted(T["group_edges"], ae, side="right")
            corr = grp < 4
            row = np.clip(((eta + 2.4) * (48 / 4.8)).astype(np.int64), 0, 47)
            col = np.clip(((phi + PI) * (96 / (2.0 * PI))).astype(np.int64), 0, 95)
            cell = row * 96 + col
            E = x[cell]; O = x[4608 + cell]; K = x[9216 + row]; L = x[9264 + row]
            fo = q * pt / 45.0
            ipt = 1.0 / pt
            rho = r - cen
            rcor = np.where(corr, cen + (1 + K) * rho + E + fo * O - L * ipt, r)
            drive = np.where(corr, rho * (1 + K), rho)
            rot[s] = q * lev[s] * drive
            res[s] = rcor
            if want_extra:
                out["row_" + s] = row[corr]; out["col_" + s] = col[corr]
        rcor_p, rcor_n = res["p"], res["n"]
        dl = rot["n"] - rot["p"]
        if dir_off:
            cosd = cdphi
        else:
            sgn = np.where(d_gen >= 0, 1.0, -1.0)
            d_rec = sgn * np.arccos(np.clip(cdphi, -1, 1))
            a = d_gen + f_pair * (d_rec - d_gen)
            cosd = np.cos(a) * np.cos(dl) - np.sin(a) * np.sin(dl)
    good_p = (r_p > -1.5) & (rcor_p > -1.0)
    good_n = (r_n > -1.5) & (rcor_n > -1.0)
    good = good_p & good_n
    pp = gpt_p / (1 + np.where(good_p, rcor_p, 0.0))
    pn = gpt_n / (1 + np.where(good_n, rcor_n, 0.0))
    mm = T["m_mu"] ** 2
    ch_p, ch_n = np.cosh(er_p), np.cosh(er_n)
    sh_p, sh_n = np.sinh(er_p), np.sinh(er_n)
    e_p = np.sqrt(pp ** 2 * ch_p ** 2 + mm)
    e_n = np.sqrt(pn ** 2 * ch_n ** 2 + mm)
    mass = np.sqrt(np.maximum(2 * mm + 2 * (e_p * e_n - pp * pn * (cosd + sh_p * sh_n)), 0.0))
    pbar = (pp + pn) / 2
    abar = (np.abs(er_p) + np.abs(er_n)) / 2
    cee = T["cell_eta_edges"]; cpe = T["cell_pt_edges"]
    valid = ((pp > T["pt_min"]) & (pn > T["pt_min"]) & (np.abs(er_p) < T["eta_max"])
             & (np.abs(er_n) < T["eta_max"]) & (abar >= cee[0]) & (abar < cee[-1])
             & (pbar >= cpe[0]) & (pbar < cpe[-1]))
    ieta = np.searchsorted(cee, abar, side="right") - 1
    ipt = np.searchsorted(cpe, pbar, side="right") - 1
    cellno = np.where(valid, ieta * T["n_pt_classes"] + ipt, -1)
    cells = T["cells"]
    row = -np.ones(n, dtype=np.int64)
    for k, cn in enumerate(cells):
        row[cellno == cn] = k
    b = np.where(good & (row >= 0), row, -1)
    me = T["mass_edges"]
    st = T["steps"]
    sel = ((b >= 0) & (mass >= me[0]) & (mass < me[-1])
           & (np.minimum(pp, pn) >= st[0]) & (np.maximum(pp, pn) >= st[1]))
    ptp = np.sqrt(np.maximum(pp ** 2 + pn ** 2 + 2 * pp * pn * cosd, 0.0))
    ipair = np.clip(np.searchsorted(T["pair_pt_edges"], ptp, side="right") - 1, 0, 13)
    imass = np.clip(np.searchsorted(me, mass, side="right") - 1, 0, len(me) - 2)
    out.update(dict(pp=pp, pn=pn, er_p=er_p, er_n=er_n, cosd=cosd, mass=mass, b=b, good=good,
                    sel=sel, ipair=ipair, imass=imass, row=row))
    return out


def hist(k, wt, nb):
    sel = k["sel"]
    idx = (k["b"][sel] * 14 + k["ipair"][sel]) * nb + k["imass"][sel]
    w = wt[sel]
    size = 12 * 14 * nb
    h = np.empty((2, 12, 14, nb))
    h[0] = np.bincount(idx, weights=w, minlength=size).reshape(12, 14, nb)
    h[1] = np.bincount(idx, weights=w * w, minlength=size).reshape(12, 14, nb)
    return h


def compute(T, P, fields, pass_table, dir_off=False, want_extra=False):
    nb = len(T["mass_edges"]) - 1
    kN = kin(T, P, "N", fields, dir_off, want_extra)
    kB = kin(T, P, "B", fields)
    w = P["w"]
    wN = w * pass_table[np.where(kN["d_gen"] >= 0, 1, 0), kN["b"]]
    res = {"N": hist(kN, wN, nb), "Nnp": hist(kN, w, nb), "B": hist(kB, w, nb),
           "nN": int(kN["sel"].sum()), "nB": int(kB["sel"].sum())}
    return res, kN, kB


def load_part(path):
    z = np.load(path)
    return {k: z[k] for k in z.files}


def swap(P):
    n = len(P["w"])
    Q = dict(P)
    for k in ("q", "pt", "gpt", "eta", "phi", "r", "center", "eta_r"):
        Q[k] = np.concatenate([P[k][n:], P[k][:n]])
    Q["pos1"] = Q["q"][:n] > 0
    return Q


def relmax(a, b):
    d = np.abs(a - b)
    s = np.maximum(np.abs(a), np.abs(b))
    s = np.where(s > 0, s, 1.0)
    return float((d / s).max())


def checks(T, P, tag, fields):
    """C1-C4, C6, C7 for one part. Returns dict of numbers."""
    n = len(P["w"])
    R = {}
    q = P["q"]
    R["C1"] = dict(opp_sign_ok=bool((q[:n].astype(int) * q[n:].astype(int) == -1).all()),
                   pos1_ok=bool((P["pos1"] == (q[:n] > 0)).all()),
                   gpt_eq_pt=bool((P["gpt"] == P["pt"].astype(np.float64)).all()),
                   r_ge_m2=bool((P["r"] >= -2).all()),
                   n_invalid_r=int((P["r"] == -2.0).sum()),
                   r_below_m2_not_exact=int(((P["r"] < -1.5) & (P["r"] != -2.0)).sum()))
    ptab = T["pass_table"]
    res, kN, kB = compute(T, P, fields, ptab, want_extra=True)
    R["C1"]["share_good_false_N"] = float(1 - kN["good"].mean())
    R["C1"]["share_good_false_B"] = float(1 - kB["good"].mean())
    # C2
    zf = np.zeros_like(fields)
    r2, kN2, kB2 = compute(T, P, zf, ptab, dir_off=True)
    gd = kN2["good"] & kB2["good"]
    R["C2"] = dict(good_equal=bool((kN2["good"] == kB2["good"]).all()),
                   max_rel_pp=relmax(kN2["pp"][gd], kB2["pp"][gd]),
                   max_rel_pn=relmax(kN2["pn"][gd], kB2["pn"][gd]),
                   max_rel_mass=relmax(kN2["mass"][gd], kB2["mass"][gd]),
                   rows_equal=bool((kN2["row"][gd] == kB2["row"][gd]).all()),
                   b_equal=bool((kN2["b"] == kB2["b"]).all()),
                   sel_equal=bool((kN2["sel"] == kB2["sel"]).all()),
                   n_sel_differ=int((kN2["sel"] != kB2["sel"]).sum()),
                   hist_Nnp_vs_B_max_rel=[relmax(r2["Nnp"][i], r2["B"][i]) for i in (0, 1)],
                   hist_Nnp_vs_B_bins_diff_1e9=int((np.abs(r2["Nnp"] - r2["B"]) > 1e-9 * np.maximum(np.abs(r2["B"]), 1e-300)).sum()))
    # C3
    Q = swap(P)
    r3, _, _ = compute(T, Q, fields, ptab)
    R["C3"] = {v: [relmax(res[v][i], r3[v][i]) for i in (0, 1)] for v in ("N", "Nnp", "B")}
    # C4
    ones = np.ones_like(ptab)
    r4, _, _ = compute(T, P, fields, ones)
    R["C4"] = dict(ones_N_equals_Nnp=bool(np.array_equal(r4["N"], r4["Nnp"])),
                   ones_max_abs_diff=float(np.abs(r4["N"] - r4["Nnp"]).max()),
                   table_in_0_1=bool(((ptab >= 0) & (ptab <= 1)).all()),
                   N0_le_Nnp0=bool((res["N"][0] <= res["Nnp"][0] * (1 + 1e-12)).all()),
                   N1_le_Nnp1=bool((res["N"][1] <= res["Nnp"][1] * (1 + 1e-12)).all()))
    # C6
    idx = np.nonzero(kN["good"])[0][:1000]
    mm = T["m_mu"]
    c6 = {}
    for nm, k in (("N", kN), ("B", kB)):
        ii = np.nonzero(k["good"])[0][:1000]
        pp, pn = k["pp"][ii], k["pn"][ii]
        ep, en = k["er_p"][ii], k["er_n"][ii]
        cd = k["cosd"][ii]
        phin = np.arccos(np.clip(cd, -1, 1))
        px = pp + pn * np.cos(phin); py = pn * np.sin(phin)
        pz = pp * np.sinh(ep) + pn * np.sinh(en)
        E = np.sqrt((pp * np.cosh(ep)) ** 2 + mm ** 2) + np.sqrt((pn * np.cosh(en)) ** 2 + mm ** 2)
        m2 = E ** 2 - px ** 2 - py ** 2 - pz ** 2
        mv = np.sqrt(np.maximum(m2, 0.0))
        c6[nm] = dict(n=int(len(ii)), max_rel=relmax(mv, k["mass"][ii]))
    R["C6"] = c6
    # C7
    c7 = {}
    ok_rc = True
    for s in ("p", "n"):
        if kN.get("row_" + s) is not None and len(kN["row_" + s]):
            ok_rc &= bool((kN["row_" + s].min() >= 0) and (kN["row_" + s].max() <= 47)
                          and (kN["col_" + s].min() >= 0) and (kN["col_" + s].max() <= 95))
    c7["row_col_in_range"] = ok_rc
    c7["cosd_N_minmax"] = [float(kN["cosd"].min()), float(kN["cosd"].max())]
    c7["cosd_N_in_range"] = bool((kN["cosd"] >= -1 - 1e-12).all() and (kN["cosd"] <= 1 + 1e-12).all())
    c7["cosd_B_in_range"] = bool((kB["cosd"] >= -1 - 1e-12).all() and (kB["cosd"] <= 1 + 1e-12).all())
    nbm = len(T["mass_edges"]) - 1
    for nm, k in (("N", kN), ("B", kB)):
        s = k["sel"]
        c7["sel_" + nm] = bool((k["b"][s].min() >= 0) and (k["b"][s].max() <= 11)
                               and (k["mass"][s].min() >= T["mass_edges"][0])
                               and (k["mass"][s].max() < T["mass_edges"][-1])
                               and (k["ipair"][s].min() >= 0) and (k["ipair"][s].max() <= 13)
                               and (k["imass"][s].max() <= nbm - 1)) if s.any() else True
    R["C7"] = c7
    return R, res


def main():
    line, inroot, out, check_parts = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
    os.makedirs(out + "/partial", exist_ok=True)
    d = os.path.join(inroot, line)
    T = load_tables(d + "/tables.npz")
    parts = sorted(glob.glob(d + "/part_*.npz"))
    nb = len(T["mass_edges"]) - 1
    fields = T["fields"]
    t0 = time.time()
    # wmin/wmax over line
    wmin, wmax, wsum = np.inf, -np.inf, 0.0
    tot = {v: np.zeros((2, 12, 14, nb)) for v in ("N", "Nnp", "B")}
    counts = {v: {"entered": 0, "read": 0} for v in tot}
    check_log = {}
    for pth in parts:
        base = os.path.basename(pth)[:-4]
        ppath = f"{out}/partial/{line}_{base[5:]}.npz"
        jpath = f"{out}/partial/{line}_{base[5:]}.json"
        if os.path.exists(ppath) and os.path.exists(jpath):
            z = np.load(ppath)
            for v in tot:
                tot[v] += z[v]
            info = json.load(open(jpath))
        else:
            P = load_part(pth)
            n = len(P["w"])
            info = {"n": n, "wmin": float(P["w"].min()), "wmax": float(P["w"].max()), "wsum": float(P["w"].sum())}
            res, _, _ = compute(T, P, fields, T["pass_table"])
            info["nN"] = res["nN"]; info["nB"] = res["nB"]
            if check_parts == "all" or (check_parts == "first2" and base in [os.path.basename(p)[:-4] for p in parts[:2]]) or (check_parts == "firstlast" and pth in (parts[0], parts[-1])):
                R, _ = checks(T, P, base, fields)
                info["checks"] = R
            np.savez(ppath, N=res["N"], Nnp=res["Nnp"], B=res["B"])
            json.dump(info, open(jpath, "w"), indent=1)
            for v in tot:
                tot[v] += res[v]
        wmin = min(wmin, info["wmin"]); wmax = max(wmax, info["wmax"]); wsum += info["wsum"]
        counts["N"]["read"] += info["n"]; counts["Nnp"]["read"] += info["n"]; counts["B"]["read"] += info["n"]
        counts["N"]["entered"] += info["nN"]; counts["Nnp"]["entered"] += info["nN"]
        counts["B"]["entered"] += info["nB"]
        if "checks" in info:
            check_log[base] = info["checks"]
        print(line, base, "n", info["n"], "nN", info["nN"], "nB", info["nB"], round(time.time() - t0, 1), "s", flush=True)
    np.savez(f"{out}/{line}.npz", N=tot["N"], Nnp=tot["Nnp"], B=tot["B"])
    # C5, C8
    c5 = {}
    for v in ("Nnp", "B"):
        h = tot[v]
        lo = wmin * h[0] * (1 - 1e-12) <= h[1]
        hi = h[1] <= wmax * h[0] * (1 + 1e-12)
        c5[v] = dict(lower_ok=bool(lo.all()), upper_ok=bool(hi.all()), total_w=float(h[0].sum()),
                     total_le_sumw=bool(h[0].sum() <= wsum * (1 + 1e-12)))
    c5["wmin"] = wmin; c5["wmax"] = wmax; c5["sum_w_all_pairs"] = wsum
    c8 = {v: dict(entered=counts[v]["entered"], sum_h0=float(tot[v][0].sum()), sum_h1=float(tot[v][1].sum())) for v in tot}
    c8["N_and_Nnp_equal_entered"] = counts["N"]["entered"] == counts["Nnp"]["entered"]
    json.dump(counts, open(f"{out}/{line}_counts.json", "w"), indent=1)
    json.dump({"C5": c5, "C8": c8, "per_part_checks": check_log, "seconds": time.time() - t0},
              open(f"{out}/{line}_selfchecks.json", "w"), indent=1)
    print(line, "done", round(time.time() - t0, 1), "s")
    print(json.dumps({"C5": c5, "C8": c8}, indent=1))


main()
