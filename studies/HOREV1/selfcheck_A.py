#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""HOREV1 self-checks of SPEC section 8, parts A (checks 1-6).

No reference number from any earlier result is used.
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import hashlib
import json
import math
import sys

import numpy as np

import horev1_impl as H

BASE = H.BASE
INPUTS = H.INPUTS
OUT = {}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text_normalised(path):
    with open(path, "rb") as fh:
        raw = fh.read()
    txt = raw.decode("utf-8").replace("\r\n", "\n").encode("utf-8")
    return hashlib.sha256(txt).hexdigest()


EXPECT = {
    "ni_data.npz": "7bc41c61cd32eb191f01b3ada4220d033268a33f351dccb457ee820a47b5241c",
    "gi_data.npz": "da2c045437801da284a278310a9bf87c12e45fdac7a1a6c1c12462b3cd994815",
    "templates_Jpsi.npz": "0625c03e678b676ffb5401b7b5d97fae5a46c093abd04e7ff37cb31d7443cfa4",
    "templates_psi2S.npz": "0f94d7bc5a1ad1b31ea3929a520207da9f49af1c78530cf08c8192c8dda352b6",
    "templates_Y1S.npz": "3466f9f5682972cc7eecb5b5be4708929542b251fd0acd6f58a523a1fe6fa2b1",
    "templates_Y2S.npz": "efe34386d007f11ce4b5f211a89e0923bbe0158027d436c81ac294557e692665",
    "templates_Y3S.npz": "67e3db13785809adf2189ee703bc70e0b1a6bb2567b7ea7a29e44302d8d54938",
    "templates_Z.npz": "5b7081457f7b414eca429c0a27467c48ad0a376bba818237ae6ad0ac812c922e",
}
EXPECT_META = {
    "SPEC.md": "51a4e2d71d0ed3799906db453fc3a6cd5fb0e22fef403e5f1a226a2040994bba",
    "inputs_sha256.json": "f57c671d463a5b635543af6fbafd5850bb5c4145103d6090d102d4e3726e2e1f",
}
SHAPES = {
    ("ni", "Jpsi_os"): (20, 14, 160),
    ("ni", "Jpsi_ss_all"): (20, 14, 160),
    ("ni", "psi2S_os"): (20, 14, 120),
    ("ni", "psi2S_ss_all"): (20, 14, 120),
    ("gi", "Z_os_all"): (20, 14, 120),
    ("gi", "Z_ss_all"): (20, 14, 120),
    ("gi", "Z_os_glob"): (20, 14, 120),
    ("gi", "Z_ss_glob"): (20, 14, 120),
    ("gi", "Ups_os_all"): (20, 14, 100),
    ("gi", "Ups_ss_all"): (20, 14, 100),
    ("gi", "Ups_os_glob"): (20, 14, 100),
    ("gi", "Ups_ss_glob"): (20, 14, 100),
}
NFINE = {"Jpsi": 800, "psi2S": 600, "Y1S": 500, "Y2S": 500, "Y3S": 500,
         "Z": 600}
NCELLS = {"Jpsi": 12, "psi2S": 12, "Y1S": 12, "Y2S": 12, "Y3S": 12, "Z": 6}


def check1():
    bad = []
    for fn, exp in EXPECT.items():
        got = sha256_file(os.path.join(INPUTS, fn))
        if got != exp:
            bad.append((fn, exp, got))
    metabad = []
    for fn, exp in EXPECT_META.items():
        got = sha256_text_normalised(os.path.join(H.PAYLOAD, fn))
        if got != exp:
            metabad.append((fn, exp, got))
    # shapes
    shapebad = []
    for (tag, k), shp in SHAPES.items():
        a = H.DATA[tag][k]
        if tuple(a.shape) != shp:
            shapebad.append((tag, k, tuple(a.shape), shp))
    # template arrays finite and shapes
    finbad = []
    variants_by_region = {}
    for cid, reg, _o, _s, _w, _r, variants, _n in H.CONFIGS:
        variants_by_region.setdefault(reg, set()).update(variants)
    for reg, variants in variants_by_region.items():
        for line in H.REGIONS[reg]["lines"]:
            t = H.TPL[line]
            cells = list(np.asarray(t["cells"]).tolist())
            if len(cells) != NCELLS[line]:
                finbad.append((line, "ncells", len(cells)))
            if np.asarray(t["edges"]).size != NFINE[line] + 1:
                finbad.append((line, "nedges", np.asarray(t["edges"]).size))
            if np.asarray(t["ptedges"]).size != 15:
                finbad.append((line, "nptedges",
                               np.asarray(t["ptedges"]).size))
            for v in variants:
                a = np.asarray(t[v], dtype=np.float64)
                if tuple(a.shape) != (2, len(cells), 14, NFINE[line]):
                    finbad.append((line, v, tuple(a.shape)))
                if not np.all(np.isfinite(a)):
                    finbad.append((line, v, "non-finite"))
    # T unit sum
    tsumbad = []
    worst = 0.0
    for cid, reg, okey, skey, weighted, ref, variants, _n in H.CONFIGS:
        r = H.REGIONS[reg]
        for v in variants:
            for cell in r["cells"]:
                h2, w2 = H.raw_templates(reg, cell, v)
                fw = None
                if weighted:
                    os3 = np.asarray(H.DATA[okey[0]][okey[1]][cell], float)
                    ss3 = np.asarray(H.DATA[skey[0]][skey[1]][cell], float)
                    fw, _ = H.upsilon_weights(reg, cell, ref, os3, ss3, None)
                T, T2, fh, tot = H.build_T(h2, w2, fw)
                d = float(np.abs(T.sum(axis=1) - 1.0).max())
                worst = max(worst, d)
                if d > 1e-12:
                    tsumbad.append((cid, v, cell, d))
    OUT["check1"] = dict(
        pass_=not (bad or metabad or shapebad or finbad or tsumbad),
        inputs_sha256_bad=bad, meta_sha256_bad=metabad,
        shape_bad=shapebad, template_bad=finbad,
        unit_sum_worst=worst, unit_sum_bad=tsumbad[:5])
    print("check1", OUT["check1"]["pass_"], "unit_sum_worst", worst, flush=True)


def check2():
    res = {}
    ok = True
    for reg in ("Jpsi", "psi2S", "Ups", "Z"):
        r = H.REGIONS[reg]
        de, fe, cg, x = H.region_grid(reg)
        cell = r["cells"][len(r["cells"]) // 2]
        variants = [c[6][0] for c in H.CONFIGS if c[1] == reg][0]
        h2, w2 = H.raw_templates(reg, cell, variants)
        T, _T2, _fh, _tot = H.build_T(h2, w2)
        mo = H.morph(T, r["poles"], 0.0, 1.0, fe, de)
        rb = H.rebin(np.asarray(T))
        rel = float(np.abs(mo - rb).max() / np.abs(rb).max())
        res[reg] = rel
        ok = ok and rel < 1e-9
    OUT["check2"] = dict(pass_=ok, rel=res)
    print("check2", ok, res, flush=True)


def check3():
    OUT["check3"] = {"regions": {}}
    allpass = True
    for reg in ("Jpsi", "psi2S", "Ups", "Z"):
        r = H.REGIONS[reg]
        de, fe, cg, x = H.region_grid(reg)
        nb = r["nb"]
        nfine = r["nfine"]
        pole = r["poles"][0]
        ib = int(np.argmin(np.abs(fe - pole)))
        ib = min(max(ib, 4), nfine - 4)
        fh = np.zeros(nfine)
        fh[ib] = 1.0
        mbin = 0.5 * (fe[ib] + fe[ib + 1])
        outr = {}
        for d in (1e-3, -1e-3):
            mo = H.morph(fh[None, :], [pole], d, 1.0, fe, de)[0]
            ref = H.rebin(fh)
            com_m = float(np.sum(mo * cg) / np.sum(mo))
            com_r = float(np.sum(ref * cg) / np.sum(ref))
            shift = com_m - com_r
            pred = d * mbin
            width = de[1] - de[0]
            area = float(np.sum(mo))
            ok = abs(shift - pred) < width and abs(area - 1.0) < 1e-12
            allpass = allpass and ok
            outr["d=%g" % d] = dict(
                pass_=bool(ok), bin_mass=mbin, com_moved=com_m, com_ref=com_r,
                shift=shift, predicted=pred, data_bin_width=float(width),
                area=area)
        outr["pass_"] = all(v["pass_"] for k, v in outr.items()
                           if k.startswith("d="))
        OUT["check3"]["regions"][reg] = outr
    OUT["check3"]["pass_"] = bool(allpass)
    print("check3", allpass, flush=True)


def _unit_norm_residual(OS, SS, tm, var, x):
    L = tm.shape[0]
    cols = H.make_cols(tm, SS, x)
    sw = 1.0 / np.sqrt(var)
    A = (cols * sw[None, :]).T
    y = OS * sw
    sc = np.sqrt((A * A).sum(axis=0))
    sc[sc == 0] = 1.0
    p = np.linalg.lstsq(A / sc, y, rcond=None)[0] / sc
    g = A.T @ (y - A @ p)
    den = np.abs(A.T @ y).max()
    return float(np.abs(g).max() / den), p


def check4():
    vals = {}
    ok = True
    for cid, reg, okey, skey, weighted, ref, variants, _n in H.CONFIGS:
        if cid not in ("A1", "A3", "A4"):
            continue
        r = H.REGIONS[reg]
        de, fe, cg, x = H.region_grid(reg)
        cell = r["cells"][0]
        v = variants[0]
        os3 = np.asarray(H.DATA[okey[0]][okey[1]][cell], float)
        ss3 = np.asarray(H.DATA[skey[0]][skey[1]][cell], float)
        OS, SS = os3.sum(axis=0), ss3.sum(axis=0)
        fw = None
        if weighted:
            fw, _ = H.upsilon_weights(reg, cell, ref, os3, ss3, cg)
        h2, w2 = H.raw_templates(reg, cell, v)
        T, _T2, _fh, _tot = H.build_T(h2, w2, fw)
        tm = H.morph(T, r["poles"], 0.0, 1.0, fe, de)
        var = np.maximum(OS, 1.0)
        rr, _p = _unit_norm_residual(OS, SS, tm, var, x)
        vals[cid] = rr
        ok = ok and rr < 1e-9
    OUT["check4"] = dict(pass_=bool(ok), max_normalised_residual=vals)
    print("check4", ok, vals, flush=True)


def check5():
    cid, reg, okey, skey = "A3", "Z", ("gi", "Z_os_all"), ("gi", "Z_ss_all")
    r = H.REGIONS[reg]
    de, fe, cg, x = H.region_grid(reg)
    cell = r["cells"][0]
    os3 = np.asarray(H.DATA[okey[0]][okey[1]][cell], float)
    ss3 = np.asarray(H.DATA[skey[0]][skey[1]][cell], float)
    OS, SS = os3.sum(axis=0), ss3.sum(axis=0)
    h2, w2 = H.raw_templates(reg, cell, "N")
    T, T2, _fh, _tot = H.build_T(h2, w2)
    f = H.fit_fixed(OS, SS, T, T2, r["poles"], de, fe, x)
    mu_rec = f["cols"].T @ f["p"]
    chi2_rec = float(np.sum((OS - mu_rec) ** 2 / f["var"]))
    dmu = float(np.abs(mu_rec - f["mu"]).max())
    dchi = abs(chi2_rec - f["chi2"]) / max(abs(f["chi2"]), 1e-300)
    dv = float(np.abs(f["var"] - f["vsolve"]).max()
               / np.abs(f["var"]).max())
    ok = dmu == 0.0 and dchi < 1e-12 and dv > 1e-12
    OUT["check5"] = dict(pass_=bool(ok), mu_max_abs_diff=dmu,
                         chi2_rel_diff=dchi, var_vs_lastsolve_rel=dv,
                         fixed_chi2=f["chi2"])
    print("check5", ok, dmu, dchi, dv, flush=True)


def check6():
    cases = [("A1", "Jpsi", 0, "V1p"), ("A3", "Z", 0, "N"),
             ("A4", "Ups", 0, "N"), ("A2", "psi2S", 0, "V1p")]
    offs = [(5.0, 1.03), (-8.0, 0.97), (3.0, 1.01)]
    out = {}
    ok_all = True
    for cid, reg, _i, v in cases:
        cfg = H.CFG_BY_ID[cid]
        _c, _reg, okey, skey, weighted, ref, variants, _n = cfg
        r = H.REGIONS[reg]
        de, fe, cg, x = H.region_grid(reg)
        selected = None
        best_n = -1.0
        for cell in r["cells"]:
            os3 = np.asarray(H.DATA[okey[0]][okey[1]][cell], float)
            if os3.sum() > best_n:
                best_n = float(os3.sum())
                selected = cell
        if selected is None:
            out[cid] = "no usable cell"
            ok_all = False
            continue
        cell = selected
        os3 = np.asarray(H.DATA[okey[0]][okey[1]][cell], float)
        ss3 = np.asarray(H.DATA[skey[0]][skey[1]][cell], float)
        OS, SS = os3.sum(axis=0), ss3.sum(axis=0)
        fw = None
        if weighted:
            fw, _ = H.upsilon_weights(reg, cell, ref, os3, ss3, cg)
        h2, w2 = H.raw_templates(reg, cell, v)
        T, T2, _fh, _tot = H.build_T(h2, w2, fw)
        f0 = H.fit_fixed(OS, SS, T, T2, r["poles"], de, fe, x, 0.0, 1.0)
        p = f0["p"]
        L = T.shape[0]
        res = {}
        for d0, s0 in offs:
            tm0 = H.morph(T, r["poles"], d0 * 1e-4, s0, fe, de)
            OSp = np.einsum("l,lb->b", p[:L], tm0) + (p[L] + p[L + 1] * x) * SS
            clos, _pc, _f = H.closure_fit(OSp, SS, T, T2, r["poles"], de, fe, x)
            okd = abs(clos["delta1e4"] - d0) < 1e-3
            oks = abs(clos["s"] - s0) < 1e-4
            okc = clos["chi2"] < 1e-6
            oke = (clos["err_delta1e4"] is not None
                   and math.isfinite(clos["err_delta1e4"])
                   and math.isfinite(clos["err_s"]))
            ok = bool(okd and oks and okc and oke)
            ok_all = ok_all and ok
            res["d0=%g,s0=%g" % (d0, s0)] = dict(
                pass_=ok, delta1e4=clos["delta1e4"], s=clos["s"],
                chi2=clos["chi2"], err_delta1e4=clos["err_delta1e4"],
                err_s=clos["err_s"], at_bound=clos["at_bound"])
        note = None
        if float(OS.sum()) <= 1e5:
            note = ("largest cell of the region, n_data below the suggested 1e5")
        out[cid] = dict(region=reg, cell=cell, variant=v,
                        n_data=float(OS.sum()), note=note,
                        results=res)
    OUT["check6"] = dict(pass_=bool(ok_all), cases=out)
    print("check6", ok_all, flush=True)


def main():
    H.load_all()
    check1()
    check2()
    check3()
    check4()
    check5()
    check6()
    with open(os.path.join(BASE, "selfcheck_A.json"), "w",
              encoding="utf-8") as fh:
        json.dump(H.sanitize(OUT), fh, indent=1)
    print("wrote selfcheck_A.json", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
