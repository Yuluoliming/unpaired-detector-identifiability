# -*- coding: utf-8 -*-
"""T7a J5.3: prefix (first 2,000,000 events, T6) vs full-record dataset.

Two comparisons per record and caliber (A = all rows, B = pass_dxy == 1):

1. prefix vs full restricted to the SAME first 2,000,000 events
   (full rows with event_index < prefix source.entry_stop). Both datasets come
   from the same file and use the same selection, so the rows are expected to be
   identical; the script verifies row-by-row equality for every loaded column
   and only falls back to a full per-cell comparison if they differ.

2. prefix vs the whole full record (prefix bias): full-sample and per-D4-cell
   med / sigma68 / f3 / f5 of r_k, d_eta, d_phi, the max |full - prefix| over
   cells, plus two-sample KS distances of the gen pT / |gen eta| / reco pT
   distributions (D and asymptotic p, computed without scipy).

The script also recomputes prefix and full goldens from the npz shards and
compares them with golden_values.json (independent golden check).

Output: verify/T7a/J5_prefix_vs_full.json

Usage (workspace root, system Python with numpy):
    py -3.10 code\t7a_prefix_check.py
"""
import json
import os
import sys
import time
from datetime import datetime, timezone

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import t3_common as C          # noqa: E402

ROOT = C.ROOT_DIR
PREFIX_ROOT = os.path.join(ROOT, "work", "datasets", "sim1235x_muons_v1")
FULL_ROOT = os.path.join(ROOT, "work", "datasets", "sim1235x_muons_full_v1")
OUT = os.path.join(ROOT, "verify", "T7a", "J5_prefix_vs_full.json")
KEYS = ["12354_TTbar", "12355_W1JetsToLNu", "12356_W2JetsToLNu",
        "12357_W3JetsToLNu"]
COLS = ["event_index", "gen_pt", "gen_eta", "gen_phi", "reco_pt", "reco_eta",
        "reco_phi", "dxy", "pass_dxy"]
TOL = 1e-12


def load_json(path):
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def load_dataset(root, key):
    """Concatenate the npz shards of one dataset; returns arrays + meta."""
    d = os.path.join(root, key)
    man = load_json(os.path.join(d, "manifest.json"))
    golden = load_json(os.path.join(d, "golden_values.json"))
    out = {c: [] for c in COLS}
    rows_per_shard = []
    for s in man["shards"]:
        z = np.load(os.path.join(d, s["file"]), allow_pickle=False)
        for c in COLS:
            out[c].append(z[c])
        rows_per_shard.append(int(z[COLS[0]].shape[0]))
        z.close()
    arrs = {c: (np.concatenate(v) if v else np.empty(0)) for c, v in out.items()}
    assert sum(rows_per_shard) == man["n_rows"], (sum(rows_per_shard), man["n_rows"])
    return man, golden, arrs


def quantities(a):
    gpt = a["gen_pt"].astype(np.float64)
    rpt = a["reco_pt"].astype(np.float64)
    deta = a["reco_eta"].astype(np.float64) - a["gen_eta"].astype(np.float64)
    dphi = ((a["reco_phi"].astype(np.float64) - a["gen_phi"].astype(np.float64)
             + np.pi) % (2.0 * np.pi) - np.pi)
    rk = np.divide(gpt, rpt, out=np.full(gpt.size, np.nan), where=rpt != 0) - 1.0
    cells = C.cell_of(gpt, a["gen_eta"]).astype(np.int16)
    return {"r_k": rk, "d_eta": deta, "d_phi": dphi}, cells


def stats_of(v):
    st = C.stats(v)
    return {k: st[k] for k in ("N", "med", "sigma68", "f3", "f5")}


def ks_2samp(a, b):
    """Two-sample Kolmogorov-Smirnov (asymptotic p); returns D and p."""
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    na, nb = a.size, b.size
    if na == 0 or nb == 0:
        return {"n_a": int(na), "n_b": int(nb), "D": None, "p_asymptotic": None}
    x = np.sort(np.concatenate([a, b]))
    cdf_a = np.searchsorted(np.sort(a), x, side="right") / float(na)
    cdf_b = np.searchsorted(np.sort(b), x, side="right") / float(nb)
    d = float(np.max(np.abs(cdf_a - cdf_b)))
    en = np.sqrt(na * nb / float(na + nb))
    lam = 2.0 * en * d
    if lam <= 0.0:
        p = 1.0
    else:
        # Kolmogorov distribution Q(lam) = 2 * sum_{k>=1} (-1)^(k-1) e^{-2 k^2 lam^2}
        k = np.arange(1, 101, dtype=np.float64)
        terms = 2.0 * ((-1.0) ** (k - 1.0)) * np.exp(-2.0 * (k ** 2) * lam ** 2)
        p = float(np.clip(np.sum(terms), 0.0, 1.0))
    return {"n_a": int(na), "n_b": int(nb), "D": d, "p_asymptotic": p,
            "en": float(en)}


def compare(prefix_vals, prefix_cells, full_vals, full_cells, mask_p, mask_f,
            label):
    """Per-cell and full-sample comparison for one caliber."""
    pv = {k: v[mask_p] for k, v in prefix_vals.items()}
    fv = {k: v[mask_f] for k, v in full_vals.items()}
    pc = prefix_cells[mask_p]
    fc = full_cells[mask_f]
    res = {
        "caliber": label,
        "n_prefix": int(mask_p.sum()),
        "n_full": int(mask_f.sum()),
        "full_sample": {},
        "cells": [],
        "outside_grid": {},
        "max_abs_diff": {},
    }
    names = ("r_k", "d_eta", "d_phi")
    for q in names:
        res["full_sample"][q] = {
            "prefix": stats_of(pv[q]),
            "full": stats_of(fv[q]),
        }
        for k in ("N", "med", "sigma68", "f3", "f5"):
            a = res["full_sample"][q]["prefix"][k]
            b = res["full_sample"][q]["full"][k]
            res["full_sample"][q].setdefault("diff", {})[k] = (
                None if (a is None or b is None) else float(b - a))
        res["outside_grid"][q] = {
            "prefix": stats_of(pv[q][pc < 0]),
            "full": stats_of(fv[q][fc < 0]),
        }
        for k in ("N", "med", "sigma68", "f3", "f5"):
            a = res["outside_grid"][q]["prefix"][k]
            b = res["outside_grid"][q]["full"][k]
            res["outside_grid"][q].setdefault("diff", {})[k] = (
                None if (a is None or b is None) else float(b - a))

    cells = []
    for i in range(C.N_ETA):
        for j in range(C.N_PT):
            cell = i * C.N_PT + j
            mp = pc == cell
            mf = fc == cell
            entry = {
                "cell": cell, "eta_bin": i, "pt_bin": j,
                "eta_range": [float(C.ETA_EDGES[i]), float(C.ETA_EDGES[i + 1])],
                "pt_range": [float(C.PT_EDGES[j]), float(C.PT_EDGES[j + 1])],
                "N_prefix": int(mp.sum()),
                "N_full": int(mf.sum()),
            }
            for q in names:
                e = {"prefix": stats_of(pv[q][mp]), "full": stats_of(fv[q][mf])}
                for k in ("med", "sigma68", "f3", "f5"):
                    a = e["prefix"][k]
                    b = e["full"][k]
                    e.setdefault("diff", {})[k] = (
                        None if (a is None or b is None) else float(b - a))
                entry[q] = e
            cells.append(entry)
    res["cells"] = cells

    for q in names:
        res["max_abs_diff"][q] = {}
        for k in ("med", "sigma68", "f3", "f5"):
            best = None
            for entry in cells:
                dv = entry[q]["diff"][k]
                if dv is None:
                    continue
                ad = abs(dv)
                if best is None or ad > best["abs_diff"]:
                    best = {"abs_diff": float(ad), "diff": float(dv),
                            "cell": entry["cell"]}
            res["max_abs_diff"][q][k] = best
    return res


def golden_check(golden, recomputed):
    """Compare golden_values.json numbers with values recomputed from npz."""
    bad = []
    for tag, rec in recomputed.items():
        g = golden["r_k"]["samples"][tag]
        for k in ("N", "med", "sigma68"):
            a = g["all"].get(k)
            b = rec["all"].get(k)
            if a != b and not (a is not None and b is not None
                               and abs(float(a) - float(b))
                               <= TOL * max(1.0, abs(float(a)))):
                bad.append([tag, "all", k, a, b])
        for gc, rc in zip(g["cells"], rec["cells"]):
            for k in ("N", "med", "sigma68"):
                a = gc.get(k)
                b = rc.get(k)
                if a != b and not (a is not None and b is not None
                                   and abs(float(a) - float(b))
                                   <= TOL * max(1.0, abs(float(a)))):
                    bad.append([tag, "cell%d" % gc["cell"], k, a, b])
        for k in ("N", "med", "sigma68"):
            a = g["outside_grid"].get(k)
            b = rec["outside_grid"].get(k)
            if a != b and not (a is not None and b is not None
                               and abs(float(a) - float(b))
                               <= TOL * max(1.0, abs(float(a)))):
                bad.append([tag, "outside", k, a, b])
    return {"n_mismatch": len(bad), "mismatches": bad[:20],
            "pass": len(bad) == 0}


def recompute_variants(vals, cells, pd):
    finite = np.isfinite(vals["r_k"])
    out = {}
    for tag, mask in (("pass_dxy_all", finite),
                      ("pass_dxy_eq_1", finite & (pd == 1))):
        v = vals["r_k"][mask]
        c = cells[mask]
        cells_l = []
        for i in range(C.N_ETA):
            for j in range(C.N_PT):
                cell = i * C.N_PT + j
                st = C.stats(v[c == cell])
                cells_l.append({"cell": cell, "N": st["N"], "med": st["med"],
                                "sigma68": st["sigma68"]})
        out[tag] = {"all": C.stats(v), "cells": cells_l,
                    "outside_grid": C.stats(v[c < 0])}
    return out


def equality_check(p_a, f_a, mask_f):
    """Row-by-row equality of prefix columns vs the first-2M subset of full."""
    cols_eq = {}
    maxdiff = {}
    for c in COLS:
        p = p_a[c]
        f = f_a[c][mask_f]
        if p.shape != f.shape:
            cols_eq[c] = False
            maxdiff[c] = None
            continue
        if p.dtype.kind in "iu" and f.dtype.kind in "iu":
            eq = bool(np.array_equal(p, f))
            maxdiff[c] = 0.0 if eq else None
        else:
            pd = np.abs(p.astype(np.float64) - f.astype(np.float64))
            finite = np.isfinite(pd)
            md = float(np.max(pd[finite])) if finite.any() else None
            maxdiff[c] = md
            eq = bool(finite.all() and md == 0.0)
        cols_eq[c] = eq
    return {"rows_equal": bool(all(cols_eq.values())),
            "columns_equal": cols_eq,
            "max_abs_row_diff": maxdiff}


def main():
    t0 = time.time()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    doc = {
        "schema": "t7a_j5_prefix_vs_full_v2",
        "generated_by": "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/t7a_prefix_check.py",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "description": "T6 prefix set (first 2,000,000 events) vs the full-record "
                       "cross-process muon datasets: (1) prefix vs the same first "
                       "2,000,000 events of the full record (row equality), (2) "
                       "prefix vs the whole record (prefix bias: per-cell med/"
                       "sigma68/f3/f5 of r_k, d_eta, d_phi for calibers A and B, "
                       "plus KS distances of gen pT, |gen eta|, reco pT).",
        "paths": {
            "prefix_root": os.path.relpath(PREFIX_ROOT, ROOT).replace("\\", "/"),
            "full_root": os.path.relpath(FULL_ROOT, ROOT).replace("\\", "/"),
        },
        "definitions": {
            "r_k": "gen_pt / reco_pt - 1",
            "d_eta": "reco_eta - gen_eta",
            "d_phi": "wrap_to_pi(reco_phi - gen_phi)",
            "med": "percentile(v, 50)", "sigma68": "(q84 - q16)/2",
            "f3": "mean(|v - med| > 3*sigma68)",
            "f5": "mean(|v - med| > 5*sigma68)",
            "caliber_A": "all rows (pass_dxy 0 and 1)",
            "caliber_B": "pass_dxy == 1 (|Muon_dxy| < 0.05 cm)",
            "cell": "eta_bin * 5 + pt_bin from gen pT and |gen_eta| (20 D4 cells)",
            "ks": "two-sample Kolmogorov-Smirnov, asymptotic p "
                  "(2*sum_k (-1)^(k-1) exp(-2 k^2 lam^2), k<=100, lam=2*en*D)",
        },
        "notes": [
            "Comparison 1 is an internal consistency check: both datasets are "
            "derived from the same ROOT file with the same selection, so rows "
            "must match exactly (prefix was read through EOS HTTP Range in T6, "
            "the full record from the local copy in T7a).",
            "Comparison 2 is the actual prefix-bias measurement: prefix rows are "
            "a subset of full rows, so the differences combine event-mix bias and "
            "statistical fluctuations (prefix N is smaller).",
            "Cells with prefix N == 0 have no prefix statistic; their diff is null.",
            "max_abs_diff is the maximum |full - prefix| over the 20 cells.",
        ],
        "records": {},
    }
    for key in KEYS:
        print("[%s] loading prefix ..." % key, flush=True)
        p_man, p_gol, p_a = load_dataset(PREFIX_ROOT, key)
        print("[%s] loading full ..." % key, flush=True)
        f_man, f_gol, f_a = load_dataset(FULL_ROOT, key)
        pv, pc = quantities(p_a)
        fv, fc = quantities(f_a)
        pd_p = np.asarray(p_a["pass_dxy"])
        pd_f = np.asarray(f_a["pass_dxy"])
        stop = p_man["source"].get("entry_stop")
        if stop is None:
            stop = int(p_a["event_index"].max()) + 1
        mask_f2m = f_a["event_index"] < int(stop)
        rec = {
            "record": f_man["record"],
            "key": key,
            "prefix": {"n_rows": int(p_man["n_rows"]),
                       "n_rows_pass_dxy": int(p_man["n_rows_pass_dxy"]),
                       "shards": int(p_man["n_shards"]),
                       "total_size_bytes": int(p_man["total_size_bytes"]),
                       "entry_stop": stop},
            "full": {"n_rows": int(f_man["n_rows"]),
                     "n_rows_pass_dxy": int(f_man["n_rows_pass_dxy"]),
                     "shards": int(f_man["n_shards"]),
                     "total_size_bytes": int(f_man["total_size_bytes"]),
                     "entry_stop": f_man["source"].get("entry_stop"),
                     "n_events": int(f_man["source"]["n_events_processed"])},
            "n_rows_ratio_prefix_over_full": (
                float(p_man["n_rows"]) / float(f_man["n_rows"])),
            "same_first_2m_events": {},
            "prefix_vs_full": {},
            "golden_check": {},
        }

        # ---- (1) prefix vs the same first-2M events of the full record ----
        eq = equality_check(p_a, f_a, mask_f2m)
        eq["n_rows_prefix"] = int(p_man["n_rows"])
        eq["n_rows_full_first_2m"] = int(mask_f2m.sum())
        eq["rows_match"] = (eq["n_rows_prefix"] == eq["n_rows_full_first_2m"])
        rec["same_first_2m_events"] = eq
        if not eq["rows_equal"]:
            # fall back to a per-cell comparison on the same event subset
            eq["calibers"] = {
                "A": compare(pv, pc, fv, fc, np.ones(pd_p.size, bool),
                             mask_f2m, "A = all rows"),
                "B": compare(pv, pc, fv, fc, pd_p == 1,
                             mask_f2m & (pd_f == 1), "B = pass_dxy == 1"),
            }
        print("[%s] first-2M rows_equal=%s (prefix %d / full %d)"
              % (key, eq["rows_equal"], p_man["n_rows"],
                 eq["n_rows_full_first_2m"]), flush=True)

        # ---- (2) prefix vs the whole full record ----
        allp = np.ones(pd_p.size, bool)
        allf = np.ones(pd_f.size, bool)
        bias = {
            "calibers": {
                "A": compare(pv, pc, fv, fc, allp, allf, "A = all rows"),
                "B": compare(pv, pc, fv, fc, pd_p == 1, pd_f == 1,
                             "B = pass_dxy == 1"),
            },
            "ks": {
                "gen_pt": ks_2samp(p_a["gen_pt"], f_a["gen_pt"]),
                "abs_gen_eta": ks_2samp(np.abs(p_a["gen_eta"].astype(np.float64)),
                                        np.abs(f_a["gen_eta"].astype(np.float64))),
                "gen_eta": ks_2samp(p_a["gen_eta"], f_a["gen_eta"]),
                "reco_pt": ks_2samp(p_a["reco_pt"], f_a["reco_pt"]),
                "abs_dxy": ks_2samp(np.abs(p_a["dxy"].astype(np.float64)),
                                    np.abs(f_a["dxy"].astype(np.float64))),
            },
            "ks_caliber_B": {
                "gen_pt": ks_2samp(p_a["gen_pt"][pd_p == 1],
                                   f_a["gen_pt"][pd_f == 1]),
                "abs_gen_eta": ks_2samp(
                    np.abs(p_a["gen_eta"].astype(np.float64))[pd_p == 1],
                    np.abs(f_a["gen_eta"].astype(np.float64))[pd_f == 1]),
            },
            "pass_dxy_fraction": {
                "prefix": float(pd_p.mean()),
                "full": float(pd_f.mean()),
                "diff": float(pd_f.mean() - pd_p.mean()),
            },
        }
        rec["prefix_vs_full"] = bias
        rec["golden_check"]["prefix"] = golden_check(
            p_gol, recompute_variants(pv, pc, pd_p))
        rec["golden_check"]["full"] = golden_check(
            f_gol, recompute_variants(fv, fc, pd_f))
        doc["records"][key] = rec
        for cal in ("A", "B"):
            md = rec["prefix_vs_full"]["calibers"][cal]["max_abs_diff"]
            print("[%s] %s max|diff| r_k med=%.3e sig68=%.3e | d_eta med=%.3e "
                  "sig68=%.3e | d_phi med=%.3e sig68=%.3e"
                  % (key, cal,
                     md["r_k"]["med"]["abs_diff"],
                     md["r_k"]["sigma68"]["abs_diff"],
                     md["d_eta"]["med"]["abs_diff"],
                     md["d_eta"]["sigma68"]["abs_diff"],
                     md["d_phi"]["med"]["abs_diff"],
                     md["d_phi"]["sigma68"]["abs_diff"]), flush=True)
        print("[%s] KS gen_pt D=%.4f p=%.3g | abs_gen_eta D=%.4f p=%.3g"
              % (key, bias["ks"]["gen_pt"]["D"], bias["ks"]["gen_pt"]["p_asymptotic"],
                 bias["ks"]["abs_gen_eta"]["D"],
                 bias["ks"]["abs_gen_eta"]["p_asymptotic"]), flush=True)
        del p_a, f_a, pv, fv

    # ---------------- global summary ----------------
    summary = {"calibers": {}, "ks": {}, "same_first_2m": {}}
    for cal in ("A", "B"):
        summary["calibers"][cal] = {}
        for q in ("r_k", "d_eta", "d_phi"):
            summary["calibers"][cal][q] = {}
            for k in ("med", "sigma68", "f3", "f5"):
                best = None
                for key, rec in doc["records"].items():
                    e = rec["prefix_vs_full"]["calibers"][cal]["max_abs_diff"][q][k]
                    if e is None:
                        continue
                    if best is None or e["abs_diff"] > best["abs_diff"]:
                        best = dict(e, key=key)
                summary["calibers"][cal][q][k] = best
    for v in ("gen_pt", "abs_gen_eta", "gen_eta", "reco_pt", "abs_dxy"):
        best = None
        for key, recok in doc["records"].items():
            e = recok["prefix_vs_full"]["ks"][v]
            if e["D"] is None:
                continue
            if best is None or e["D"] > best["D"]:
                best = dict(e, key=key)
        summary["ks"][v] = best
    for key, reck in doc["records"].items():
        summary["same_first_2m"][key] = {
            "rows_equal": reck["same_first_2m_events"]["rows_equal"],
            "n_rows_prefix": reck["same_first_2m_events"]["n_rows_prefix"],
            "n_rows_full_first_2m": reck["same_first_2m_events"]["n_rows_full_first_2m"],
        }
    doc["summary"] = summary
    doc["elapsed_s"] = round(time.time() - t0, 1)
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, ensure_ascii=False, indent=1)
    print("wrote %s (%.1f KB, %.1f s)"
          % (OUT, os.path.getsize(OUT) / 1024.0, doc["elapsed_s"]), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
