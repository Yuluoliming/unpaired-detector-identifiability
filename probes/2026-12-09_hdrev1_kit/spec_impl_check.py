# -*- coding: utf-8 -*-
"""Kit of HDREV1 (NOT part of the payload): a sandbox implementation written from task_book/HDREV1_payload/SPEC.md only.

Label: probe; written by the specification's author (Sonnet 5.5 sub-agent) as a run-through; it is NOT the independent implementation.
Output: D:/otus_program_data/hdrev1_ref/impl_check/ (not studies/).  CPU only, 4 threads.
usage: python -B spec_impl_check.py [smoke]
"""
import json
import os
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["OMP_NUM_THREADS"] = "4"
import awkward as ak  # noqa: E402
import numpy as np  # noqa: E402
import uproot  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
OUT = "D:/otus_program_data/hdrev1_ref/impl_check" + ("_smoke" if len(sys.argv) > 1 else "")
SMOKE = len(sys.argv) > 1
FILES = {"B": "D:/cms_opendata/12365/Run2012B_DoubleMuParked.root", "C": "D:/cms_opendata/12366/Run2012C_DoubleMuParked.root"}
PI = np.pi
M_MU = 0.1056583745
M2 = M_MU * M_MU
KB = 0.299792458e-2 * 3.8
STEM = {"z": ("both", 60.0, 120.0, 1), "charm_os": ("os", 2.60, 4.10, 2), "charm_ss": ("ss", 2.60, 4.10, 2),
        "ups_os": ("os", 8.50, 11.50, 2), "ups_ss": ("ss", 8.90, 10.90, 2)}


def wrap(f):
    return (f + PI) % (2 * PI) - PI


def mass1(pt1, e1, f1, pt2, e2, f2):
    E1 = np.sqrt(pt1 * pt1 * np.cosh(e1) ** 2 + M2)
    E2 = np.sqrt(pt2 * pt2 * np.cosh(e2) ** 2 + M2)
    return np.sqrt(np.clip(2 * M2 + 2 * (E1 * E2 - pt1 * pt2 * (np.cos(f1 - f2) + np.sinh(e1) * np.sinh(e2))), 0, None))


def mass2(pt1, e1, f1, pt2, e2, f2):
    E1 = np.sqrt((pt1 * np.cosh(e1)) ** 2 + M2)
    E2 = np.sqrt((pt2 * np.cosh(e2)) ** 2 + M2)
    dot = pt1 * pt2 * (np.cos(f1 - f2) + np.sinh(e1) * np.sinh(e2))
    return np.sqrt(np.maximum(2.0 * M2 + 2.0 * (E1 * E2 - dot), 0.0))


def ptpair(pt1, f1, pt2, f2):
    return np.hypot(pt1 * np.cos(f1) + pt2 * np.cos(f2), pt1 * np.sin(f1) + pt2 * np.sin(f2))


def decay_point(pt1, f1, pt2, f2, q1, r1, r2, s1, s2):
    px, py = pt1 * np.cos(f1) + pt2 * np.cos(f2), pt1 * np.sin(f1) + pt2 * np.sin(f2)
    ptp = np.hypot(px, py)
    det = np.sin(f2 - f1)
    valid = (np.abs(r1) < 50) & (np.abs(r2) < 50) & (s1 > 0) & (s1 < 10) & (s2 > 0) & (s2 < 10)
    ok = valid & (np.abs(det) > 1e-3) & (ptp > 0)
    dd = np.where(ok, det, 1.0)
    a1, a2 = np.where(ok, r1, 0.0), np.where(ok, r2, 0.0)
    vx = (a1 * np.cos(f2) - a2 * np.cos(f1)) / dd
    vy = (a1 * np.sin(f2) - a2 * np.sin(f1)) / dd
    path1 = vx * np.cos(f1) + vy * np.sin(f1)
    path2 = vx * np.cos(f2) + vy * np.sin(f2)
    f1v = np.where(ok, wrap(f1 - q1 * KB * path1 / pt1), f1)
    f2v = np.where(ok, wrap(f2 + q1 * KB * path2 / pt2), f2)
    pp = np.where(ptp > 0, ptp, 1.0)
    L = np.where(ok, vx * px / pp + vy * py / pp, np.nan)
    return dict(valid=valid, ok=ok, f1v=f1v, f2v=f2v, L=L)


def extract(tag, path):
    tree = uproot.open(path)["Events"]
    n = int(tree.num_entries)
    stop = min(n, 1_000_000) if SMOKE else n
    acc = {s: {} for s in STEM}
    cnt = {"events": 0, "two_muons": 0, "in_acceptance": 0}
    names = ["Muon_pt", "Muon_eta", "Muon_phi", "Muon_charge", "Muon_dxy", "Muon_dxyErr"]
    for b, rep in tree.iterate(["nMuon", "run"] + names, step_size=1_000_000, entry_stop=stop, library="ak", report=True):
        nm = ak.to_numpy(b["nMuon"]).astype(np.int64)
        off = np.cumsum(nm) - nm
        two = nm == 2
        i0 = off[two]
        v = {}
        for nme in names:
            flat = ak.to_numpy(ak.flatten(b[nme]))
            v[nme] = (flat[i0], flat[i0 + 1])
        run = ak.to_numpy(b["run"])[two]
        entry = int(rep.tree_entry_start) + np.nonzero(two)[0].astype(np.int64)
        pt1, pt2 = v["Muon_pt"][0].astype(np.float64), v["Muon_pt"][1].astype(np.float64)
        e1, e2 = v["Muon_eta"][0].astype(np.float64), v["Muon_eta"][1].astype(np.float64)
        f1, f2 = v["Muon_phi"][0].astype(np.float64), v["Muon_phi"][1].astype(np.float64)
        qq = v["Muon_charge"][0].astype(np.int64) * v["Muon_charge"][1].astype(np.int64)
        accp = (pt1 > 3.5) & (pt2 > 3.5) & (np.abs(e1) < 2.4) & (np.abs(e2) < 2.4) & (qq != 0)
        cnt["events"] += int(nm.size)
        cnt["two_muons"] += int(two.sum())
        cnt["in_acceptance"] += int(accp.sum())
        m1 = mass1(pt1, e1, f1, pt2, e2, f2)
        m2 = mass2(pt1, e1, f1, pt2, e2, f2)
        for stem, (sg, lo, hi, form) in STEM.items():
            m = m1 if form == 1 else m2
            s = accp & (m >= lo) & (m < hi)
            if sg == "os":
                s &= qq < 0
            elif sg == "ss":
                s &= qq > 0
            a = acc[stem]
            a.setdefault("m", []).append(m[s])
            if sg == "both":
                a.setdefault("os", []).append((qq < 0)[s])
            for k, nme, dt in (("pt1", "Muon_pt", 0), ("pt2", "Muon_pt", 1), ("eta1", "Muon_eta", 0), ("eta2", "Muon_eta", 1), ("phi1", "Muon_phi", 0),
                               ("phi2", "Muon_phi", 1), ("dxy1", "Muon_dxy", 0), ("dxy2", "Muon_dxy", 1), ("dxyErr1", "Muon_dxyErr", 0), ("dxyErr2", "Muon_dxyErr", 1)):
                a.setdefault(k, []).append(v[nme][dt][s].astype(np.float32))
            a.setdefault("q1", []).append(v["Muon_charge"][0][s].astype(np.int8))
            a.setdefault("q2", []).append(v["Muon_charge"][1][s].astype(np.int8))
            a.setdefault("run", []).append(run[s].astype(np.int32))
            a.setdefault("entry", []).append(entry[s])
    tabs = {}
    rows = {}
    for stem in STEM:
        t = {k: np.concatenate(x) for k, x in acc[stem].items()}
        rows[stem] = int(t["entry"].size)
        tabs[stem] = t
        np.savez(os.path.join(OUT, "A_%s_%s.npz" % (stem, tag)), **{k: x for k, x in t.items() if k != "q2"})
    rows["z_os"] = int(tabs["z"]["os"].sum())
    rows["z_ss"] = int((~tabs["z"]["os"]).sum())
    cnt["rows"] = rows
    return tabs, cnt, n


def cell_of(pt1, e1, pt2, e2):
    pbar = 0.5 * (pt1 + pt2)
    abar = 0.5 * (np.abs(e1) + np.abs(e2))
    ieta = np.searchsorted([0.0, 0.6, 1.2, 1.8, 2.4], abar, side="right") - 1
    ipt = np.searchsorted([3.5, 5.0, 8.0, 15.0, 40.0, 200.0], pbar, side="right") - 1
    good = (abar >= 0.0) & (abar < 2.4) & (pbar >= 3.5) & (pbar < 200.0) & (pt1 > 3.5) & (pt2 > 3.5) & (np.abs(e1) < 2.4) & (np.abs(e2) < 2.4)
    return np.where(good, ieta * 5 + ipt, -1)


PTE = np.array([0, 5, 10, 15, 20, 25, 30, 35, 40, 50, 60, 80, 100, 150, 1000.0])
REG = {"Jpsi": (2.70, 3.50, 0.005), "psi2S": (3.40, 4.00, 0.005), "Ups": (8.90, 10.90, 0.020), "Z": (60.0, 120.0, 0.5)}
ONIA = (2, 3, 7, 8, 12, 13, 17, 18)
ZC = (4, 8, 9, 13, 14)


def edges(reg):
    lo, hi, w = REG[reg]
    n = int(round((hi - lo) / w))
    return np.linspace(lo, hi, n + 1)


def fill_hist(h, reg, cells, sel, cell, ptp, m):
    ed = edges(reg)
    nb = ed.size - 1
    s = sel & (m >= ed[0]) & (m < ed[-1]) & np.isin(cell, cells)
    ib = np.clip(np.searchsorted(ed, m[s], side="right") - 1, 0, nb - 1)
    ip = np.clip(np.searchsorted(PTE, ptp[s], side="right") - 1, 0, 13)
    np.add.at(h, (cell[s], ip, ib), 1.0)


def g(t, k):
    return np.asarray(t[k]).astype(np.float64)


def main():
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    wall = {}
    counts, tables, nev = {}, {}, {}
    for tag, path in FILES.items():
        tables[tag], counts[tag], nev[tag] = extract(tag, path)
    json.dump(counts, open(os.path.join(OUT, "A_counts.json"), "w"), indent=1)
    wall["A"] = time.time() - t0
    print("A done %.0f s" % wall["A"], flush=True)
    chk = []
    # ---- self-checks of A
    for tag in tables:
        for stem, t in tables[tag].items():
            sg, lo, hi, form = STEM[stem]
            e = t["entry"]
            ok1 = bool(np.all(np.diff(e) > 0) and e.min() >= 0 and e.max() < nev[tag])
            pt1, pt2, e1, e2, f1, f2 = [g(t, k) for k in ("pt1", "pt2", "eta1", "eta2", "phi1", "phi2")]
            mm = (mass1 if form == 1 else mass2)(pt1, e1, f1, pt2, e2, f2)
            mo = (mass2 if form == 1 else mass1)(pt1, e1, f1, pt2, e2, f2)
            r2 = float(np.max(np.abs(mm - t["m"]) / t["m"]))
            r2o = float(np.max(np.abs(mo - t["m"]) / t["m"]))
            acc = bool(np.all((pt1 > 3.5) & (pt2 > 3.5) & (np.abs(e1) < 2.4) & (np.abs(e2) < 2.4)) and np.all((t["m"] >= lo) & (t["m"] < hi)))
            q = t["q1"].astype(int) * t["q2"].astype(int)
            qok = bool(np.all(np.abs(t["q1"]) == 1)) and (bool(np.all(q > 0)) if sg == "ss" else bool(np.all(q < 0)) if sg == "os" else bool(np.all((q < 0) == t["os"])))
            d1 = int(np.sum((t["dxy1"] == -999) != (t["dxyErr1"] == -999)) + np.sum((t["dxy2"] == -999) != (t["dxyErr2"] == -999)))
            nan = bool(any(np.isnan(t[k]).any() for k in ("m", "pt1", "pt2", "eta1", "eta2", "phi1", "phi2")))
            chk.append("A %s %s: entry_ok=%s  rel_m(own form)=%.2e rel_m(other form)=%.2e  acc_range=%s  charges=%s  dxy_iff_violations=%d  nan=%s" % (tag, stem, ok1, r2, r2o, acc, qok, d1, nan))
        a = tables[tag]
        chk.append("A %s: no entry in both charm_os and ups_os: %s; in_acc>=z: %s; z_os+z_ss==z: %s" % (
            tag, np.intersect1d(a["charm_os"]["entry"], a["ups_os"]["entry"]).size == 0, counts[tag]["in_acceptance"] >= counts[tag]["rows"]["z"],
            counts[tag]["rows"]["z_os"] + counts[tag]["rows"]["z_ss"] == counts[tag]["rows"]["z"]))
    # ---- Part C and D
    t1 = time.time()
    H = {}
    for reg in ("Jpsi", "psi2S"):
        nb = edges(reg).size - 1
        for k in ("os", "ss", "os_all", "ss_all"):
            H["%s_%s" % (reg, k)] = np.zeros((20, 14, nb))
    HU = {}
    for reg in ("Ups", "Z"):
        nb = edges(reg).size - 1
        for sg in ("os", "ss"):
            for ver in ("all", "glob"):
                HU["%s_%s_%s" % (reg, sg, ver)] = np.zeros((20, 14, nb))
    hc = {}
    direct = {"Jpsi_ss_all": 0, "Jpsi_os": 0, "psi2S_ss_all": 0, "psi2S_os": 0, "Z_os_glob": 0, "Ups_os_glob": 0}
    flips = 0
    Lpos = Lneg = 0
    nbig = nmov = 0
    for tag in ("B", "C"):
        hc[tag] = {}
        for stem in ("charm_os", "charm_ss"):
            t = tables[tag][stem]
            pt1, pt2, e1, e2, f1, f2, q1 = [g(t, k) for k in ("pt1", "pt2", "eta1", "eta2", "phi1", "phi2", "q1")]
            r1, r2, s1, s2 = [g(t, k) for k in ("dxy1", "dxy2", "dxyErr1", "dxyErr2")]
            m = t["m"]
            cell = cell_of(pt1, e1, pt2, e2)
            steps = (cell >= 0) & (np.minimum(pt1, pt2) >= 8.0) & (np.maximum(pt1, pt2) >= 13.0)
            v = decay_point(pt1, f1, pt2, f2, q1, r1, r2, s1, s2)
            ptst = ptpair(pt1, f1, pt2, f2)
            base = steps & np.isin(cell, ONIA)
            if stem == "charm_os":
                mc = np.where(v["ok"], mass2(pt1, e1, v["f1v"], pt2, e2, v["f2v"]), m)
                ptv = ptpair(pt1, v["f1v"], pt2, v["f2v"])
                for reg in ("Jpsi", "psi2S"):
                    fill_hist(H[reg + "_os"], reg, ONIA, steps & v["valid"], cell, ptv, mc)
                    fill_hist(H[reg + "_os_all"], reg, ONIA, steps, cell, ptst, m)
                hc[tag][stem] = {"steps_in_onia_cell": int(base.sum()), "valid": int((base & v["valid"]).sum()), "ok": int((base & v["ok"]).sum())}
                direct["Jpsi_os"] += int((steps & v["valid"] & np.isin(cell, ONIA) & (mc >= 2.70) & (mc < 3.50)).sum())
                direct["psi2S_os"] += int((steps & v["valid"] & np.isin(cell, ONIA) & (mc >= 3.40) & (mc < 4.00)).sum())
                sel = steps & v["ok"] & np.isin(cell, ONIA)
                for lo_, hi_ in ((2.70, 3.50),):
                    flips += int((sel & (((m >= lo_) & (m < hi_)) != ((mc >= lo_) & (mc < hi_)))).sum())
                oks = steps & v["ok"]
                Lpos += int((v["L"][oks] > 0.5).sum())
                Lneg += int((v["L"][oks] < -0.5).sum())
                dphi = np.abs(wrap(v["f1v"][v["ok"]] - f1[v["ok"]]))
                dphi2 = np.abs(wrap(v["f2v"][v["ok"]] - f2[v["ok"]]))
                nbig += int(((dphi >= 0.5) | (dphi2 >= 0.5)).sum())
                nmov += int(v["ok"].sum())
                chk.append("C %s os: dxy==-999 pairs valid? %s ; phiv in [-pi,pi): %s" % (tag, bool(np.any(v["valid"] & ((r1 == -999) | (r2 == -999)))),
                                                                                         bool(np.all((v["f1v"] >= -PI) & (v["f1v"] < PI)))))
            else:
                for reg in ("Jpsi", "psi2S"):
                    fill_hist(H[reg + "_ss"], reg, ONIA, steps & v["valid"], cell, ptst, m)
                    fill_hist(H[reg + "_ss_all"], reg, ONIA, steps, cell, ptst, m)
                hc[tag][stem] = {"steps_in_onia_cell": int(base.sum()), "valid": int((base & v["valid"]).sum())}
                direct["Jpsi_ss_all"] += int((base & (m >= 2.70) & (m < 3.50)).sum())
                direct["psi2S_ss_all"] += int((base & (m >= 3.40) & (m < 4.00)).sum())
        for stem, reg in (("ups_os", "Ups"), ("ups_ss", "Ups"), ("z", "Z")):
            t = tables[tag][stem]
            pt1, pt2, e1, e2, f1, f2 = [g(t, k) for k in ("pt1", "pt2", "eta1", "eta2", "phi1", "phi2")]
            cell = cell_of(pt1, e1, pt2, e2)
            ptp = ptpair(pt1, f1, pt2, f2)
            gl = decay_point(pt1, f1, pt2, f2, g(t, "q1"), g(t, "dxy1"), g(t, "dxy2"), g(t, "dxyErr1"), g(t, "dxyErr2"))["valid"]
            if reg == "Ups":
                base = (cell >= 0) & (np.minimum(pt1, pt2) >= 8.0) & (np.maximum(pt1, pt2) >= 13.0)
                cells = ONIA
                signs = {"os" if stem == "ups_os" else "ss": np.ones(cell.size, bool)}
            else:
                base = cell >= 0
                cells = ZC
                signs = {"os": t["os"], "ss": ~t["os"]}
            for sg, ssel in signs.items():
                fill_hist(HU["%s_%s_all" % (reg, sg)], reg, cells, base & ssel, cell, ptp, t["m"])
                fill_hist(HU["%s_%s_glob" % (reg, sg)], reg, cells, base & ssel & gl, cell, ptp, t["m"])
                if reg == "Z" and sg == "os":
                    ed = edges("Z")
                    direct["Z_os_glob"] += int((base & ssel & gl & np.isin(cell, ZC) & (t["m"] >= 60.0) & (t["m"] < 120.0)).sum())
                if reg == "Ups" and sg == "os":
                    direct["Ups_os_glob"] += int((base & ssel & gl & np.isin(cell, ONIA) & (t["m"] >= 8.9) & (t["m"] < 10.9)).sum())
    np.savez_compressed(os.path.join(OUT, "C_charm.npz"), **H)
    np.savez_compressed(os.path.join(OUT, "D_ups_z.npz"), **HU)
    json.dump(hc, open(os.path.join(OUT, "H_counts.json"), "w"), indent=1)
    wall["C_D"] = time.time() - t1
    # ---- self-checks of C and D
    allh = dict(H, **HU)
    chk.append("CD 1 non-negative integers: %s" % all(bool(np.all(h >= 0) and np.all(h == np.floor(h))) for h in allh.values()))
    cellsets = {"Jpsi": ONIA, "psi2S": ONIA, "Ups": ONIA, "Z": ZC}
    ok1 = True
    for k, h in allh.items():
        cs = cellsets[k.split("_")[0]]
        out_ = np.ones(20, bool)
        out_[list(cs)] = False
        ok1 &= bool(np.all(h[out_] == 0))
    chk.append("CD 1 cells outside the set empty: %s" % ok1)
    chk.append("CD 2 glob <= all: %s" % all(bool(np.all(HU[k.replace("all", "glob")] <= HU[k])) for k in HU if k.endswith("_all")))
    chk.append("CD 3 direct counts: " + "; ".join("%s hist %d direct %d" % (k, int((allh[k].sum())), direct[k]) for k in direct))
    chk.append("CD 4 sums: Jpsi_os %d Jpsi_os_all %d psi2S_os %d psi2S_os_all %d ; pairs on different sides of 2.70/3.50 after the move: %d" % (
        H["Jpsi_os"].sum(), H["Jpsi_os_all"].sum(), H["psi2S_os"].sum(), H["psi2S_os_all"].sum(), flips))
    chk.append("CD 5 L>0.5: %d  L<-0.5: %d  ratio %.1f (>= 5 required)" % (Lpos, Lneg, Lpos / max(Lneg, 1)))
    chk.append("CD 6 ok pairs moved by >= 0.5 rad: %d of %d (fraction %.2e; 99.9%% needs < 1e-3)" % (nbig, nmov, nbig / max(nmov, 1)))
    wall["total"] = time.time() - t0
    chk.append("wall %s" % json.dumps({k: round(x, 1) for k, x in wall.items()}))
    open(os.path.join(OUT, "X_selfchecks.txt"), "w").write("\n".join(chk))
    print("\n".join(chk))


if __name__ == "__main__":
    main()
