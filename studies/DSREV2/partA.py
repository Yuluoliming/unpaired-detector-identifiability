import os, sys, json, time
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np, uproot, awkward as ak

OUT = r"C:/Users/AhrixMarin/Desktop/otus_program/studies/DSREV2/"
FILES = {"B": "D:/cms_opendata/12365/Run2012B_DoubleMuParked.root",
         "C": "D:/cms_opendata/12366/Run2012C_DoubleMuParked.root"}
M2 = 0.1056583745 * 0.1056583745


def mass1(p1, e1, f1, p2, e2, f2):
    E1 = np.sqrt(p1 * p1 * np.cosh(e1) ** 2 + M2)
    E2 = np.sqrt(p2 * p2 * np.cosh(e2) ** 2 + M2)
    return np.sqrt(np.clip(2 * M2 + 2 * (E1 * E2 - p1 * p2 * (np.cos(f1 - f2) + np.sinh(e1) * np.sinh(e2))), 0, None))


def mass2(p1, e1, f1, p2, e2, f2):
    E1 = np.sqrt((p1 * np.cosh(e1)) ** 2 + M2)
    E2 = np.sqrt((p2 * np.cosh(e2)) ** 2 + M2)
    dot = p1 * p2 * (np.cos(f1 - f2) + np.sinh(e1) * np.sinh(e2))
    return np.sqrt(np.maximum(2.0 * M2 + 2.0 * (E1 * E2 - dot), 0.0))


MU = ["pt", "eta", "phi", "dxy", "dxyErr", "dz", "dzErr", "pfRelIso04_all", "charge"]
EV = ["run", "PV_npvs", "MET_pt", "MET_phi"]
RANGES = {"charm": (2.60, 4.10), "upsilon": (8.50, 11.50), "z": (60.0, 120.0)}


def process(tag):
    t0 = time.time()
    f = uproot.open(FILES[tag])
    tree = f["Events"]
    nev = tree.num_entries
    br = ["nMuon"] + EV + ["Muon_" + b for b in MU]
    A1 = {}
    A2 = {k: {} for k in RANGES}
    cnt = dict(events=int(nev), two_muons=0, in_acceptance=0, opposite_sign_in_acceptance=0,
               opposite_sign_60_120=0, same_sign_60_120=0)
    for arr in tree.iterate(br, step_size="150 MB", library="ak"):
        # entry start
        pass
    return None


def main(tag):
    t0 = time.time()
    tree = uproot.open(FILES[tag])["Events"]
    nev = tree.num_entries
    br = ["nMuon"] + EV + ["Muon_" + b for b in MU]
    A1 = []
    A2 = {k: [] for k in RANGES}
    cnt = dict(events=int(nev), two_muons=0, in_acceptance=0, opposite_sign_in_acceptance=0,
               opposite_sign_60_120=0, same_sign_60_120=0)
    start = 0
    for ch in tree.iterate(br, step_size="200 MB", library="ak"):
        n = len(ch)
        nmu = ak.to_numpy(ch["nMuon"])
        sel = np.nonzero(nmu == 2)[0]
        entry = (start + sel).astype(np.int64)
        start += n
        cnt["two_muons"] += len(sel)
        if len(sel) == 0:
            continue
        sub = ch[sel]
        g = {}
        for b in MU:
            a = ak.to_numpy(ak.flatten(sub["Muon_" + b])).reshape(-1, 2)
            g[b] = a
        ev = {b: ak.to_numpy(sub[b]) for b in EV}
        pt1 = g["pt"][:, 0].astype(np.float64); pt2 = g["pt"][:, 1].astype(np.float64)
        e1 = g["eta"][:, 0].astype(np.float64); e2 = g["eta"][:, 1].astype(np.float64)
        f1 = g["phi"][:, 0].astype(np.float64); f2 = g["phi"][:, 1].astype(np.float64)
        q1 = g["charge"][:, 0].astype(np.int64); q2 = g["charge"][:, 1].astype(np.int64)
        qq = q1 * q2
        acc = (pt1 > 3.5) & (pt2 > 3.5) & (np.abs(e1) < 2.4) & (np.abs(e2) < 2.4) & (qq != 0)
        cnt["in_acceptance"] += int(acc.sum())
        cnt["opposite_sign_in_acceptance"] += int((acc & (qq < 0)).sum())
        m1 = mass1(pt1, e1, f1, pt2, e2, f2)
        m2 = mass2(pt1, e1, f1, pt2, e2, f2)
        k1 = acc & (m1 >= 60) & (m1 < 120)
        cnt["opposite_sign_60_120"] += int((k1 & (qq < 0)).sum())
        cnt["same_sign_60_120"] += int((k1 & (qq > 0)).sum())

        def col(name, i, dt=None):
            a = g[name][:, i]
            return a if dt is None else a.astype(dt)

        if k1.any():
            k = k1
            d = dict(m=m1[k], os=(qq[k] < 0))
            for nm, br_ in [("pt", "pt"), ("eta", "eta"), ("phi", "phi")]:
                d[nm + "1"] = g[br_][k, 0].astype(np.float32); d[nm + "2"] = g[br_][k, 1].astype(np.float32)
            d["q1"] = g["charge"][k, 0].astype(np.int8); d["q2"] = g["charge"][k, 1].astype(np.int8)
            for nm, br_ in [("dxy", "dxy"), ("dxyErr", "dxyErr"), ("dz", "dz"), ("iso", "pfRelIso04_all")]:
                d[nm + "1"] = g[br_][k, 0].astype(np.float32); d[nm + "2"] = g[br_][k, 1].astype(np.float32)
            d["met"] = ev["MET_pt"][k].astype(np.float32)
            d["met_phi"] = ev["MET_phi"][k].astype(np.float32)
            d["npvs"] = ev["PV_npvs"][k].astype(np.int32)
            d["run"] = ev["run"][k].astype(np.int32)
            d["entry"] = entry[k]
            A1.append(d)
        for key, (lo, hi) in RANGES.items():
            k = acc & (qq < 0) & (m2 >= lo) & (m2 < hi)
            if not k.any():
                continue
            d = dict(m=m2[k])
            for nm in ["pt", "eta", "phi"]:
                d[nm + "1"] = g[nm][k, 0].astype(np.float32); d[nm + "2"] = g[nm][k, 1].astype(np.float32)
            d["q1"] = g["charge"][k, 0].astype(np.int8)
            for nm in ["dxy", "dxyErr", "dz", "dzErr"]:
                d[nm + "1"] = g[nm][k, 0].astype(np.float32); d[nm + "2"] = g[nm][k, 1].astype(np.float32)
            d["run"] = ev["run"][k].astype(np.int32)
            d["entry"] = entry[k]
            A2[key].append(d)
        print(tag, start, "/", nev, "%.0fs" % (time.time() - t0), flush=True)
    assert start == nev
    def cat(lst):
        return {k: np.concatenate([d[k] for d in lst]) for k in lst[0]}
    np.savez(OUT + "A_pairs_dm%s.npz" % tag, **cat(A1))
    cnt["pairs"] = {}
    for key in RANGES:
        c = cat(A2[key])
        np.savez(OUT + "A_dxy_%s_%s.npz" % (key, tag), **c)
        cnt["pairs"][key] = int(len(c["m"]))
    json.dump(cnt, open(OUT + "X_counts_%s.json" % tag, "w"))
    print(tag, "done", cnt, "%.0fs" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
