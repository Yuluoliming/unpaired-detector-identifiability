"""HDREV1 Part A: ROOT files -> tables of muon pairs (SPEC section 3).

Usage: python -B X_partA.py B|C
Resumable at chunk granularity: a chunk whose five table files and counter file
already exist in X_tmp/ is skipped.
"""
import os
for _k, _v in (("CUDA_VISIBLE_DEVICES", "-1"), ("OMP_NUM_THREADS", "4"),
               ("NUMEXPR_NUM_THREADS", "4"), ("PYTHONIOENCODING", "utf-8")):
    os.environ[_k] = _v
import glob
import json
import sys
import time

import numpy as np
import awkward as ak
import uproot

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from X_common import mass_form1, mass_form2  # noqa: E402

OUT = os.path.dirname(os.path.abspath(__file__))
TMP = os.path.join(OUT, "X_tmp")
CHUNK = 1_000_000

ROOT = {"B": r"D:/cms_opendata/12365/Run2012B_DoubleMuParked.root",
        "C": r"D:/cms_opendata/12366/Run2012C_DoubleMuParked.root"}

BR = ["nMuon", "run", "Muon_pt", "Muon_eta", "Muon_phi", "Muon_dxy",
      "Muon_dxyErr", "Muon_charge"]

# stem: (sign, lo, hi, form)   sign in {"both","os","ss"}
TABLES = [("z", "both", 60.0, 120.0, 1),
          ("charm_os", "os", 2.60, 4.10, 2),
          ("charm_ss", "ss", 2.60, 4.10, 2),
          ("ups_os", "os", 8.50, 11.50, 2),
          ("ups_ss", "ss", 8.90, 10.90, 2)]

COLS = ["m", "pt1", "eta1", "phi1", "pt2", "eta2", "phi2", "q1",
        "dxy1", "dxy2", "dxyErr1", "dxyErr2", "run", "entry"]
DT = {"m": np.float64, "pt1": np.float32, "eta1": np.float32, "phi1": np.float32,
      "pt2": np.float32, "eta2": np.float32, "phi2": np.float32, "q1": np.int8,
      "dxy1": np.float32, "dxy2": np.float32, "dxyErr1": np.float32,
      "dxyErr2": np.float32, "run": np.int32, "entry": np.int64}


def table_cols(stem):
    return COLS + (["os"] if stem == "z" else [])


def empty_cols(stem):
    d = {c: np.zeros(0, dtype=DT[c]) for c in COLS}
    if stem == "z":
        d["os"] = np.zeros(0, dtype=bool)
    return d


def process_chunk(arr, e0, n_ev):
    """arr: awkward arrays of the chunk; returns counters + per-table column dicts."""
    nmu = np.asarray(arr["nMuon"], dtype=np.int64)
    sel2 = nmu == 2
    n_two = int(sel2.sum())
    cnt = {"events": int(n_ev), "two_muons": n_two, "in_acceptance": 0,
           "rows": {}, "checks": {}}
    out = {t[0]: empty_cols(t[0]) for t in TABLES}
    if n_two == 0:
        for t in TABLES:
            cnt["rows"][t[0]] = 0
            if t[0] == "z":
                cnt["rows"]["z_os"] = 0
                cnt["rows"]["z_ss"] = 0
        return cnt, out

    sub = arr[sel2]
    f64 = np.float64
    pt1 = ak.to_numpy(sub["Muon_pt"][:, 0]).astype(f64)
    eta1 = ak.to_numpy(sub["Muon_eta"][:, 0]).astype(f64)
    phi1 = ak.to_numpy(sub["Muon_phi"][:, 0]).astype(f64)
    pt2 = ak.to_numpy(sub["Muon_pt"][:, 1]).astype(f64)
    eta2 = ak.to_numpy(sub["Muon_eta"][:, 1]).astype(f64)
    phi2 = ak.to_numpy(sub["Muon_phi"][:, 1]).astype(f64)
    q1i = ak.to_numpy(sub["Muon_charge"][:, 0]).astype(np.int64)
    q2i = ak.to_numpy(sub["Muon_charge"][:, 1]).astype(np.int64)
    qq = q1i * q2i
    run_all = np.asarray(arr["run"], dtype=np.int32)[sel2]
    ent = np.arange(e0, e0 + n_ev, dtype=np.int64)[sel2]

    acc = ((pt1 > 3.5) & (pt2 > 3.5) & (np.abs(eta1) < 2.4)
           & (np.abs(eta2) < 2.4) & (qq != 0))
    cnt["in_acceptance"] = int(acc.sum())

    m1 = mass_form1(pt1, eta1, phi1, pt2, eta2, phi2)
    m2 = mass_form2(pt1, eta1, phi1, pt2, eta2, phi2)

    for stem, sign, lo, hi, form in TABLES:
        m = m1 if form == 1 else m2
        mask = acc & (m >= lo) & (m < hi)
        if sign == "os":
            mask &= (qq < 0)
        elif sign == "ss":
            mask &= (qq > 0)
        nrow = int(mask.sum())
        cnt["rows"][stem] = nrow
        if stem == "z":
            cnt["rows"]["z_os"] = int((mask & (qq < 0)).sum())
            cnt["rows"]["z_ss"] = int((mask & (qq > 0)).sum())

        # ---- in-pass violations (check 3 and 5), q2 is not stored ----
        q1s = q1i[mask]
        q2s = q2i[mask]
        v_acc = int((~acc[mask]).sum())
        if sign == "os":
            v_sign = int((~(qq[mask] < 0)).sum())
            v_chg = int((q2s != -q1s).sum())
        elif sign == "ss":
            v_sign = int((~(qq[mask] > 0)).sum())
            v_chg = int((q2s != q1s).sum())
        else:
            v_sign = int((qq[mask] == 0).sum())
            v_chg = int((np.where(qq[mask] < 0, q2s != -q1s, q2s != q1s)).sum())
        mm = m[mask]
        v_rng = int((~((mm >= lo) & (mm < hi))).sum())
        v_q1 = int((np.abs(q1s) != 1).sum())
        d1 = ak.to_numpy(sub["Muon_dxy"][:, 0])[mask]
        e1 = ak.to_numpy(sub["Muon_dxyErr"][:, 0])[mask]
        d2 = ak.to_numpy(sub["Muon_dxy"][:, 1])[mask]
        e2 = ak.to_numpy(sub["Muon_dxyErr"][:, 1])[mask]
        v_dxy = int((((d1 == -999) != (e1 == -999))
                     | ((d2 == -999) != (e2 == -999))).sum())
        cols = {}
        cols["m"] = mm
        cols["pt1"] = pt1[mask].astype(np.float32)
        cols["eta1"] = eta1[mask].astype(np.float32)
        cols["phi1"] = phi1[mask].astype(np.float32)
        cols["pt2"] = pt2[mask].astype(np.float32)
        cols["eta2"] = eta2[mask].astype(np.float32)
        cols["phi2"] = phi2[mask].astype(np.float32)
        cols["q1"] = q1s.astype(np.int8)
        cols["dxy1"] = d1
        cols["dxy2"] = d2
        cols["dxyErr1"] = e1
        cols["dxyErr2"] = e2
        cols["run"] = run_all[mask]
        cols["entry"] = ent[mask]
        if stem == "z":
            cols["os"] = (qq[mask] < 0)
        out[stem] = cols
        cnt["checks"][stem] = {"rows": nrow, "viol_acceptance": v_acc,
                               "viol_sign": v_sign, "viol_range": v_rng,
                               "viol_absq1": v_q1, "viol_charge_pair": v_chg,
                               "viol_dxy_minus999": v_dxy}
    return cnt, out


def main():
    tag = sys.argv[1]
    os.makedirs(TMP, exist_ok=True)
    t0 = time.time()
    f = uproot.open(ROOT[tag])
    tree = f["Events"]
    nev = int(tree.num_entries)
    nch = (nev + CHUNK - 1) // CHUNK
    print(f"[{tag}] entries={nev} chunks={nch}", flush=True)

    for ci in range(nch):
        s = ci * CHUNK
        e = min(s + CHUNK, nev)
        cpath = os.path.join(TMP, f"cnt_{tag}_{ci:05d}.json")
        done = os.path.exists(cpath) and all(
            os.path.exists(os.path.join(TMP, f"{t[0]}_{tag}_{ci:05d}.npz"))
            for t in TABLES)
        if done:
            continue
        arr = tree.arrays(BR, entry_start=s, entry_stop=e, library="ak")
        cnt, out = process_chunk(arr, s, e - s)
        cnt["entry_start"] = s
        cnt["entry_stop"] = e
        for stem in out:
            np.savez(os.path.join(TMP, f"{stem}_{tag}_{ci:05d}.npz"), **out[stem])
        with open(cpath, "w", encoding="utf-8") as fh:
            json.dump(cnt, fh)
        print(f"  chunk {ci+1}/{nch} [{s},{e}) two={cnt['two_muons']} "
              f"rows={cnt['rows']} {time.time()-t0:.1f}s", flush=True)

    # ---- concatenate ----
    counts = {"events": nev, "two_muons": 0, "in_acceptance": 0, "rows": {},
              "checks": {}}
    for stem in [t[0] for t in TABLES]:
        counts["rows"][stem] = 0
    counts["rows"]["z_os"] = 0
    counts["rows"]["z_ss"] = 0
    for ci in range(nch):
        with open(os.path.join(TMP, f"cnt_{tag}_{ci:05d}.json"), encoding="utf-8") as fh:
            c = json.load(fh)
        counts["two_muons"] += c["two_muons"]
        counts["in_acceptance"] += c["in_acceptance"]
        for k, v in c["rows"].items():
            counts["rows"][k] += v
        for stem, chk in c["checks"].items():
            d = counts["checks"].setdefault(stem, {k: 0 for k in chk})
            for k, v in chk.items():
                d[k] += v

    tables = {}
    for stem in [t[0] for t in TABLES]:
        parts = [np.load(os.path.join(TMP, f"{stem}_{tag}_{ci:05d}.npz"))
                 for ci in range(nch)]
        d = {}
        for c in table_cols(stem):
            d[c] = np.concatenate([p[c] for p in parts]) if parts else empty_cols(stem)[c]
        tables[stem] = d
        np.savez(os.path.join(OUT, f"A_{stem}_{tag}.npz"), **d)

    with open(os.path.join(OUT, f"X_counts_{tag}.json"), "w", encoding="utf-8") as fh:
        json.dump(counts, fh, indent=1)

    # ---- self-checks 1,2,4,6,7 (check 3 and 5 are recorded above) ----
    res = {}
    res["check3_and_5_from_pass"] = counts["checks"]
    chk = {}
    for stem in tables:
        t = tables[stem]
        ent = t["entry"]
        inc = bool(np.all(np.diff(ent) > 0))
        chk[stem] = {"n": int(ent.size),
                     "entry_strictly_increasing": inc,
                     "entry_ge_0": bool(np.all(ent >= 0)),
                     "entry_lt_events": bool(np.all(ent < nev))}
        # check 2: recompute both forms from the stored float32 columns
        pt1 = t["pt1"].astype(np.float64)
        eta1 = t["eta1"].astype(np.float64)
        phi1 = t["phi1"].astype(np.float64)
        pt2 = t["pt2"].astype(np.float64)
        eta2 = t["eta2"].astype(np.float64)
        phi2 = t["phi2"].astype(np.float64)
        m = t["m"]
        for fname, fn in (("form1", mass_form1), ("form2", mass_form2)):
            r = fn(pt1, eta1, phi1, pt2, eta2, phi2)
            with np.errstate(divide="ignore", invalid="ignore"):
                rel = np.abs(r - m) / np.abs(m)
            chk[stem][f"recompute_{fname}_max_rel"] = float(rel.max()) if rel.size else 0.0
            chk[stem][f"recompute_{fname}_ok"] = bool(rel.size == 0 or rel.max() < 1e-9)
        # check 6: no NaN
        nan = 0
        for c in ("m", "pt1", "eta1", "phi1", "pt2", "eta2", "phi2"):
            nan += int(np.isnan(t[c]).sum())
        chk[stem]["n_nan"] = nan
        # check 3 post: acceptance / sign / |q1|
        a = ((pt1 > 3.5) & (pt2 > 3.5) & (np.abs(eta1) < 2.4)
             & (np.abs(eta2) < 2.4))
        chk[stem]["post_viol_acceptance"] = int((~a).sum())
        chk[stem]["post_viol_absq1"] = int((np.abs(t["q1"]) != 1).sum())
    # check 4
    e_os = tables["charm_os"]["entry"]
    e_up = tables["ups_os"]["entry"]
    common = np.intersect1d(e_os, e_up)
    chk["check4_common_entries_charm_os_ups_os"] = int(common.size)
    # check 7
    rows_z = counts["rows"]["z"]
    chk["check7_in_acceptance_ge_z"] = bool(counts["in_acceptance"] >= rows_z)
    chk["check7_z_os_plus_ss_eq_z"] = bool(
        counts["rows"]["z_os"] + counts["rows"]["z_ss"] == rows_z)
    res["checks"] = chk
    res["counts"] = counts
    res["wall_seconds"] = round(time.time() - t0, 1)
    with open(os.path.join(OUT, f"X_selfchecks_A_{tag}.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps(chk, indent=1), flush=True)
    print(f"[{tag}] done in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
