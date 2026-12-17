# -*- coding: utf-8 -*-
"""Sandbox run-through of task_book/TMREV1_payload/SPEC.md, written by Fable from the text of the SPEC (probe; CPU, numpy).

NOT an independent second implementation: Fable had checked the SPEC against the existing chain before writing this.
Its purpose is the project rule "the payload is run through in a sandbox along the path the executor will walk
before it is dispatched": the part files are read one by one from the kit folder, the three variants are
accumulated, the self-checks C1 to C8 of section 5 are run on the real inputs, and the output has the layout of
section 4 so that compare.py can read it.

usage: tmrev_impl_fable.py --inputs D:/otus_program_data/tmrev_kit/smoke/inputs --out <folder> [--lines psi2S,Y1S,Y2S,Y3S]
                           [--checks-parts 2]   (C2, C3, C6 are run on the first parts only; C1, C4, C5, C7, C8 on all)
"""
import argparse
import json
import os
import sys
import time

import numpy as np

PI = np.pi
VARS = ("N", "Nnp", "B")


def tables(folder):
    z = np.load(os.path.join(folder, "tables.npz"))
    return {k: z[k] for k in z.files}


def halves(P, name, swap=False):
    """positive-muon and negative-muon versions of a per-muon array (convention 5); swap = self-check C3"""
    a = P[name]
    n = a.shape[0] // 2
    a1, a2 = (a[n:], a[:n]) if swap else (a[:n], a[n:])
    q = P["q"]
    pos1 = (q[n:] > 0) if swap else P["pos1"]
    a1, a2 = a1.astype(np.float64), a2.astype(np.float64)          # convention 1: float32 -> float64 first, exact
    return np.where(pos1, a1, a2), np.where(pos1, a2, a1)


def look(T, key, gpt, aeta):
    k = np.clip(np.searchsorted(T["lever_eta_edges"], aeta, side="right") - 1, 0, 7)
    out = np.empty_like(gpt)
    lg = np.log(gpt)
    for c in range(8):
        m = k == c
        if m.any():
            out[m] = np.interp(lg[m], np.log(T["lever_mean_pt"][c]), T["lever_" + key][c])
    return out


def one_part(P, T, fields=None, direction=True, pass_table=None, swap=False, want=VARS, c6=False):
    """histogram contributions [2, 12, 14, nbins] of one part for the wanted variants, plus diagnostics"""
    x = T["fields"] if fields is None else fields
    PT = T["pass_table"] if pass_table is None else pass_table
    KB = float(T["kb_gev_per_cm"])
    mm = float(T["m_mu"]) ** 2
    medges, pedges = T["mass_edges"], T["pair_pt_edges"]
    nb = medges.size - 1
    w = P["w"].astype(np.float64)
    n = w.size
    cd = P["cdphi"].astype(np.float64)
    pt_p, pt_n = halves(P, "pt", swap)
    g_p, g_n = halves(P, "gpt", swap)
    eta_p, eta_n = halves(P, "eta", swap)
    phi_p, phi_n = halves(P, "phi", swap)
    r_p, r_n = halves(P, "r", swap)
    c_p, c_n = halves(P, "center", swap)
    er_p, er_n = halves(P, "eta_r", swap)

    def muon(q, pt, gpt, eta, phi, r, c):
        ae = np.abs(eta)
        corr = np.searchsorted(T["group_edges"], ae, side="right") < 4                      # 3.1
        row = np.clip(((eta + 2.4) * (48 / 4.8)).astype(np.int64), 0, 47)                    # 3.2
        col = np.clip(((phi + PI) * (96 / (2.0 * PI))).astype(np.int64), 0, 95)
        cell = row * 96 + col
        E, O, K, L = x[cell], x[4608 + cell], x[9216 + row], x[9264 + row]
        fo, ipt = q * pt / 45.0, 1.0 / pt
        rp = look(T, "r_p_cm", gpt, ae)                                                      # 3.3
        sd = look(T, "sigma_dphi_independent", gpt, ae)
        sr = look(T, "sigma_rel_pt", gpt, ae)
        lev = KB * rp / gpt
        rho = r - c                                                                          # 3.4
        rcor = np.where(corr, c + (1.0 + K) * rho + E + fo * O - L * ipt, r)
        drive = np.where(corr, rho * (1.0 + K), rho)
        return dict(corr=corr, row=row, col=col, rcor=rcor, rot=q * lev * drive, sd=sd, corterm=KB * rp * sr / gpt)

    Mp = muon(+1.0, pt_p, g_p, eta_p, phi_p, r_p, c_p)
    Mn = muon(-1.0, pt_n, g_n, eta_n, phi_n, r_n, c_n)
    ind = Mp["sd"] ** 2 + Mn["sd"] ** 2
    cor = Mp["corterm"] ** 2 + Mn["corterm"] ** 2
    f_pair = np.sqrt(ind / (ind + cor))
    d_gen = ((phi_n - phi_p + PI) % (2 * PI)) - PI
    with np.errstate(invalid="ignore"):
        sgn = np.where(d_gen >= 0, 1.0, -1.0)
        d_rec = sgn * np.arccos(np.clip(cd, -1.0, 1.0))
        a = d_gen + f_pair * (d_rec - d_gen)
        dl = Mn["rot"] - Mp["rot"]
        cosd_N = np.cos(a) * np.cos(dl) - np.sin(a) * np.sin(dl)
    if not direction:
        cosd_N = cd                                                                          # the "off" switch of C2
    chp, shp, chn, shn = np.cosh(er_p), np.sinh(er_p), np.cosh(er_n), np.sinh(er_n)
    dpos = (d_gen >= 0).astype(np.int64)
    cells = T["cells"].astype(np.int64)
    npt = int(T["n_pt_classes"])
    ce, cp = T["cell_eta_edges"], T["cell_pt_edges"]
    out, diag = {}, {}
    kin = {}
    for v in want:
        if v == "B":
            rc_p, rc_n, cosd = r_p, r_n, cd
        else:
            rc_p, rc_n, cosd = Mp["rcor"], Mn["rcor"], cosd_N
        key = "B" if v == "B" else "C"
        if key not in kin:
            with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
                gd_p = (r_p > -1.5) & (rc_p > -1.0)                                          # 3.4, last paragraph
                gd_n = (r_n > -1.5) & (rc_n > -1.0)
                good = gd_p & gd_n
                pp = g_p / (1.0 + np.where(gd_p, rc_p, 0.0))
                pn = g_n / (1.0 + np.where(gd_n, rc_n, 0.0))
                ep = np.sqrt(pp * pp * chp * chp + mm)                                       # 3.5
                en = np.sqrt(pn * pn * chn * chn + mm)
                mass = np.sqrt(np.maximum(2.0 * mm + 2.0 * (ep * en - pp * pn * (cosd + shp * shn)), 0.0))
                pbar, abar = 0.5 * (pp + pn), 0.5 * (np.abs(er_p) + np.abs(er_n))            # 3.6
                valid = ((pp > T["pt_min"]) & (pn > T["pt_min"]) & (np.abs(er_p) < T["eta_max"]) & (np.abs(er_n) < T["eta_max"])
                         & (abar >= ce[0]) & (abar < ce[-1]) & (pbar >= cp[0]) & (pbar < cp[-1]))
                ieta = np.searchsorted(ce, abar, side="right") - 1
                ipt = np.searchsorted(cp, pbar, side="right") - 1
                cell = np.where(valid, ieta * npt + ipt, -1)
                row = np.full(n, -1, dtype=np.int64)
                for k, cnum in enumerate(cells):
                    row[cell == cnum] = k
                b = np.where(good & (row >= 0), row, -1)
                sel = ((b >= 0) & (mass >= medges[0]) & (mass < medges[-1])                  # 3.8
                       & (np.minimum(pp, pn) >= T["steps"][0]) & (np.maximum(pp, pn) >= T["steps"][1]))
                ptp = np.sqrt(np.maximum(pp * pp + pn * pn + 2.0 * pp * pn * cosd, 0.0))     # 3.9
            idx = np.nonzero(sel)[0]
            ipair = np.clip(np.searchsorted(pedges, ptp[idx], side="right") - 1, 0, 13)
            imass = np.clip(np.searchsorted(medges, mass[idx], side="right") - 1, 0, nb - 1)
            flat = (b[idx] * 14 + ipair) * nb + imass
            kin[key] = dict(idx=idx, flat=flat, b=b, good=good, pp=pp, pn=pn, mass=mass, cosd=cosd, ipair=ipair, imass=imass)
        K_ = kin[key]
        wt = w[K_["idx"]]
        if v == "N":
            wt = wt * PT[dpos[K_["idx"]], K_["b"][K_["idx"]]]
        h = np.empty((2, 12 * 14 * nb))
        h[0] = np.bincount(K_["flat"], weights=wt, minlength=12 * 14 * nb)
        h[1] = np.bincount(K_["flat"], weights=wt * wt, minlength=12 * 14 * nb)
        out[v] = h.reshape(2, 12, 14, nb)
        diag[v] = dict(entered=int(K_["idx"].size), good_false=int((~K_["good"]).sum()))
    diag["kin"] = kin
    diag["corr_rows_ok"] = bool(((Mp["row"] >= 0) & (Mp["row"] <= 47) & (Mp["col"] >= 0) & (Mp["col"] <= 95)).all()
                                and ((Mn["row"] >= 0) & (Mn["row"] <= 47) & (Mn["col"] >= 0) & (Mn["col"] <= 95)).all())
    if c6 and "C" in kin:                                                                    # C6: mass by four-vectors
        K_ = kin["C"]
        j = np.nonzero(K_["good"])[0][:1000]
        pp, pn, cosd = K_["pp"][j], K_["pn"][j], np.clip(K_["cosd"][j], -1.0, 1.0)
        phn = np.arccos(cosd)
        px = pp + pn * np.cos(phn)
        py = pn * np.sin(phn)
        pz = pp * np.sinh(er_p[j]) + pn * np.sinh(er_n[j])
        ee = np.sqrt((pp * np.cosh(er_p[j])) ** 2 + mm) + np.sqrt((pn * np.cosh(er_n[j])) ** 2 + mm)
        m4 = np.sqrt(np.maximum(ee * ee - px * px - py * py - pz * pz, 0.0))
        diag["C6_max_rel"] = float(np.max(np.abs(m4 - K_["mass"][j]) / np.maximum(K_["mass"][j], 1e-300)))
    return out, diag


def rel(a, b):
    d = np.abs(a - b)
    den = np.maximum(np.abs(a), np.abs(b))
    return float(np.max(np.divide(d, den, out=np.zeros_like(d), where=den > 0))) if d.size else 0.0


def run_line(inputs, line, out, checks_parts):
    folder = os.path.join(inputs, line)
    T = tables(folder)
    parts = sorted(f for f in os.listdir(folder) if f.startswith("part_") and f.endswith(".npz"))
    nb = T["mass_edges"].size - 1
    H = {v: np.zeros((2, 12, 14, nb)) for v in VARS}
    cnt = {v: 0 for v in VARS}
    read = 0
    C = dict(C1_bad_parts=[], good_false_share=None, C2=[], C3=[], C4_exact=True, C4_bound=True, C6=[], C7=True, wmin=np.inf, wmax=-np.inf, sumw=0.0)
    ngf = 0
    t0 = time.time()
    for ip, fn in enumerate(parts):
        z = np.load(os.path.join(folder, fn))
        P = {k: z[k] for k in z.files}
        n = P["w"].size
        read += n
        q = P["q"]
        ok1 = bool((q[:n].astype(np.int64) * q[n:].astype(np.int64) == -1).all() and (P["pos1"] == (q[:n] > 0)).all()
                   and (P["gpt"] == P["pt"].astype(np.float64)).all() and (P["r"] >= -2.0).all())
        if not ok1:
            C["C1_bad_parts"].append(fn)
        o, d = one_part(P, T, c6=(ip < checks_parts))
        for v in VARS:
            H[v] += o[v]
            cnt[v] += d[v]["entered"]
        ngf += d["N"]["good_false"]
        C["C7"] = C["C7"] and d["corr_rows_ok"]
        kc = d["kin"]["C"]
        sel_c = kc["idx"]
        cs = kc["cosd"][sel_c]
        C["C7"] = bool(C["C7"] and (np.abs(cs) <= 1 + 1e-12).all() and (kc["b"][sel_c] >= 0).all() and (kc["b"][sel_c] <= 11).all()
                       and (kc["ipair"] >= 0).all() and (kc["ipair"] <= 13).all())
        C["wmin"], C["wmax"], C["sumw"] = min(C["wmin"], float(P["w"].min())), max(C["wmax"], float(P["w"].max())), C["sumw"] + float(P["w"].sum())
        # C4: with the pass table replaced by ones N equals Nnp exactly; with the real table N <= Nnp in every bin
        o1, _ = one_part(P, T, pass_table=np.ones_like(T["pass_table"]), want=("N",))
        C["C4_exact"] = bool(C["C4_exact"] and np.array_equal(o1["N"], o["Nnp"]))
        C["C4_bound"] = bool(C["C4_bound"] and (o["N"][0] <= o["Nnp"][0] * (1 + 1e-12)).all() and (o["N"][1] <= o["Nnp"][1] * (1 + 1e-12)).all())
        if ip < checks_parts:
            if "C6_max_rel" in d:
                C["C6"].append(d["C6_max_rel"])
            # C2: fields zero and the direction step off reproduce B
            o2, d2 = one_part(P, T, fields=np.zeros_like(T["fields"]), direction=False, want=("Nnp", "B"))
            k2, kb = d2["kin"]["C"], d2["kin"]["B"]
            C["C2"].append(dict(part=fn, pt_rel=max(rel(k2["pp"], kb["pp"]), rel(k2["pn"], kb["pn"])),
                                mass_rel=rel(np.nan_to_num(k2["mass"]), np.nan_to_num(kb["mass"])),
                                rows_equal=bool(np.array_equal(k2["b"], kb["b"])), hist_rel=rel(o2["Nnp"], o2["B"]),
                                hist_equal=bool(np.array_equal(o2["Nnp"], o2["B"]))))
            # C3: the two halves of the muon arrays exchanged
            o3, _ = one_part(P, T, swap=True)
            C["C3"].append(dict(part=fn, **{v: rel(o3[v], o[v]) for v in VARS}))
        print("   %s %s: %d pairs, entered N %d B %d  (%.1f s)" % (line, fn, n, d["N"]["entered"], d["B"]["entered"], time.time() - t0), flush=True)
    C["good_false_share"] = ngf / max(read, 1)
    # C5: weight bounds per bin and the totals
    c5 = True
    for v in ("Nnp", "B"):
        h0, h1 = H[v][0], H[v][1]
        c5 = c5 and bool((h1 >= C["wmin"] * h0 * (1 - 1e-12) - 1e-300).all() and (h1 <= C["wmax"] * h0 * (1 + 1e-12) + 1e-300).all())
    C["C5_bins"] = c5
    C["C5_totals"] = {v: bool(H[v][0].sum() <= C["sumw"] * (1 + 1e-12)) for v in VARS}
    C["C8"] = {v: dict(entered=cnt[v], sum_w=float(H[v][0].sum()), sum_w2=float(H[v][1].sum())) for v in VARS}
    C["C8_N_equals_Nnp_entered"] = bool(cnt["N"] == cnt["Nnp"])
    os.makedirs(out, exist_ok=True)
    np.savez(os.path.join(out, line + ".npz"), **H)
    json.dump({"pairs_read": read, "entered": cnt}, open(os.path.join(out, line + "_counts.json"), "w", encoding="utf-8"), indent=1)
    C["seconds"] = time.time() - t0
    C["parts"] = len(parts)
    C["pairs_read"] = read
    return C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lines", default="psi2S,Y1S,Y2S,Y3S")
    ap.add_argument("--checks-parts", type=int, default=2)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    res = {}
    for line in a.lines.split(","):
        print("== %s" % line, flush=True)
        res[line] = run_line(a.inputs, line, a.out, a.checks_parts)
        c = res[line]
        print("   C1 bad parts %d ; good false %.5f ; C2 %s ; C3 %s ; C4 exact %s bound %s ; C5 bins %s totals %s ; C6 %s ; C7 %s ; C8 %s ; %.0f s"
              % (len(c["C1_bad_parts"]), c["good_false_share"], json.dumps(c["C2"]), json.dumps(c["C3"]), c["C4_exact"], c["C4_bound"], c["C5_bins"],
                 json.dumps(c["C5_totals"]), c["C6"], c["C7"], json.dumps(c["C8"]), c["seconds"]), flush=True)
    json.dump(res, open(os.path.join(a.out, "selfchecks.json"), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
