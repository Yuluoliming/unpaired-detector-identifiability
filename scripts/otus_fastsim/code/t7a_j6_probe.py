"""T7a J6 probe: composition of the TTbar dphi tail and cross-checks.

Loads the derived full TTbar set, the 12353 val set and the ambiguity cache,
then splits rows by the reco-gen dR of the pair, by |dxy| and by the ambiguity
flag.  Output: tmp/t7a_j6_probe.json (analysis artifact, strict JSON; non-finite
numbers are stored as null).
"""
import json
import math
import os
import sys
import time

import numpy as np

import t7a_j6_measure as M

OUT = os.path.join(M.ROOT, "tmp", "t7a_j6_probe.json")
CACHE = os.path.join(M.ROOT, "tmp", "t7a_j6_cache", "amb_12354.npz")


def clean(o):
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        v = float(o)
        return v if math.isfinite(v) else None
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def f(x):
    if x is None:
        return None
    x = float(x)
    return x if math.isfinite(x) else None


def load_amb():
    z = np.load(CACHE)
    return {"keys": z["keys"], "amb_final": z["amb_final"].astype(bool),
            "amb_any": z["amb_any"].astype(bool),
            "min_dR_final": z["min_dR_final"], "min_dR_any": z["min_dR_any"]}


def amb_on_rows(d, amb):
    idx = np.searchsorted(amb["keys"], d["keys"])
    ok = (idx < amb["keys"].size) & (amb["keys"][np.minimum(idx, amb["keys"].size - 1)] == d["keys"])
    out = {}
    for name in ("amb_final", "amb_any"):
        v = np.zeros(d["keys"].size, dtype=bool)
        v[ok] = amb[name][idx[ok]]
        out[name] = v
    mn = np.full(d["keys"].size, np.inf)
    mn[ok] = amb["min_dR_final"][idx[ok]]
    out["min_dR_final"] = mn
    out["matched"] = int(ok.sum())
    return out


def block(d, m):
    v = d["dphi"][m]
    q = M.qstats_charge(v, d["q"][m])
    return {"n": int(m.sum()), "dphi": M.qstats(v),
            "std": f(np.std(v.astype(np.float64))),
            "qdphi": {k: q[k] for k in ("mean", "sem", "z_mean", "med", "sigma68")},
            "charge_mismatch_fraction": f(np.mean(~d["charge_match"][m])) if m.any() else None,
            "tight_id_fraction": f(np.mean(d["tightId"][m] == 1)) if m.any() else None}


def main():
    t0 = time.time()
    cols_tt = M.COLS_TT + ["tightId"]
    tt, man_tt = M.load_npz(M.TT_KEY, cols_tt)
    ref, man_ref = M.load_npz(M.REF_DATASET, M.COLS_REF + ["tightId"], root=M.REF_ROOT,
                               split_val=M.SPLIT_VAL)
    print("loaded tt=%d ref=%d in %.1f s" % (tt["gen_pt"].size, ref["gen_pt"].size,
                                             time.time() - t0), flush=True)
    dtt = M.derive(tt)
    dref = M.derive(ref)
    dtt["tightId"] = tt["tightId"].astype(np.uint8)
    dref["tightId"] = ref["tightId"].astype(np.uint8)
    del tt, ref
    amb = load_amb()
    att = amb_on_rows(dtt, amb)
    aref = amb_on_rows(dref, amb)

    masks_tt = {"A": np.ones(dtt["gen_pt"].size, dtype=bool),
                "B": dtt["pass_dxy"] == 1}
    masks_ref = {"A": np.ones(dref["gen_pt"].size, dtype=bool),
                 "B": dref["pass_dxy"] == 1}

    doc = {"schema": "t7a_j6_probe_v1",
           "generated_by": "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/t7a_j6_probe.py",
           "serialization_note": "non-finite numbers (e.g. open bin edges) are stored as null; null hi means +inf",
           "inputs": {"ttbar": {"dataset": M.TT_KEY, "n_rows": int(dtt["gen_pt"].size),
                                "n_rows_B": int(masks_tt["B"].sum()),
                                "n_events_processed": man_tt.get("source", {}).get("n_events_processed")},
                      "reference": {"dataset": M.REF_DATASET, "split": 1,
                                    "n_rows": int(dref["gen_pt"].size),
                                    "n_rows_B": int(masks_ref["B"].sum()),
                                    "n_events_processed": man_ref.get("source", {}).get("n_events_processed")},
                      "ambiguity_cache": {"path": os.path.relpath(CACHE, M.ROOT).replace("\\", "/"),
                                          "rows_matched_ttbar": att["matched"],
                                          "rows_matched_reference": aref["matched"]}},
           "keys": {}, "overall_std": {}}

    for tag, d in (("ttbar", dtt), ("reference", dref)):
        u, c = np.unique(d["keys"], return_counts=True)
        doc["keys"][tag] = {"n_rows": int(d["keys"].size), "n_unique": int(u.size),
                            "n_duplicate_rows": int(d["keys"].size - u.size),
                            "max_multiplicity": int(c.max()) if c.size else 0}

    for tag, d, masks in (("ttbar", dtt, masks_tt), ("reference", dref, masks_ref)):
        for cal, m in masks.items():
            v = d["dphi"][m].astype(np.float64)
            doc["overall_std"]["%s_%s" % (tag, cal)] = {
                "N": int(v.size), "std": f(np.std(v)),
                "sigma68": f(M.qstats(v)["sigma68"]),
                "frac_abs_gt_0p01": f(np.mean(np.abs(v) > M.FRAC_CUT)),
                "frac_abs_gt_0p001": f(np.mean(np.abs(v) > 0.001))}

    dr_edges = [0.0, 0.001, 0.005, 0.01, 0.03, 0.1, np.inf]
    dr_labels = ["0-0.001", "0.001-0.005", "0.005-0.01", "0.01-0.03",
                 "0.03-0.1", ">=0.1"]
    doc["by_dR"] = {}
    for cal in ("A", "B"):
        doc["by_dR"][cal] = {}
        for tag, d, m0 in (("ttbar", dtt, masks_tt[cal]), ("reference", dref, masks_ref[cal])):
            rows = []
            for i, lab in enumerate(dr_labels):
                lo, hi = dr_edges[i], dr_edges[i + 1]
                m = m0 & (d["dR"] >= lo) & (d["dR"] < hi)
                e = block(d, m)
                e.update({"label": lab, "lo": lo, "hi": hi,
                          "fraction_of_caliber": f(m.sum() / max(1, m0.sum())),
                          "n_tail": int((m & (np.abs(d["dphi"]) > M.FRAC_CUT)).sum())})
                rows.append(e)
                print("by_dR[%s][%s] %-12s n=%-8d frac=%.4f tail=%d s68=%s fgt=%s cm=%.4f tid=%.3f"
                      % (cal, tag, lab, e["n"], e["fraction_of_caliber"], e["n_tail"],
                         e["dphi"]["sigma68"], e["dphi"]["frac_abs_gt_0p01"],
                         e["charge_mismatch_fraction"] or -1,
                         e["tight_id_fraction"] or -1), flush=True)
            doc["by_dR"][cal][tag] = rows

    # ---- tail composition ----
    tail = {}
    for tag, d, masks in (("ttbar", dtt, masks_tt), ("reference", dref, masks_ref)):
        for cal, m in masks.items():
            tm = m & (np.abs(d["dphi"]) > M.FRAC_CUT)
            comp = {"n_tail": int(tm.sum()), "by_dR": {}, "by_abs_dxy": {},
                    "by_charge_match": {}, "by_tight_id": {}}
            for i, lab in enumerate(dr_labels[:-1]):
                lo, hi = dr_edges[i], dr_edges[i + 1]
                comp["by_dR"][lab] = int((tm & (d["dR"] >= lo) & (d["dR"] < hi)).sum())
            for lo, hi, lab in ((0, 0.001, "0-0.001"), (0.001, 0.005, "0.001-0.005"),
                                (0.005, 0.02, "0.005-0.02"), (0.02, 0.05, "0.02-0.05"),
                                (0.05, np.inf, ">=0.05")):
                comp["by_abs_dxy"][lab] = int((tm & (d["dxy_abs"] >= lo) & (d["dxy_abs"] < hi)).sum())
            comp["by_charge_match"]["match"] = int((tm & d["charge_match"]).sum())
            comp["by_charge_match"]["mismatch"] = int((tm & ~d["charge_match"]).sum())
            comp["by_tight_id"]["tight"] = int((tm & (d["tightId"] == 1)).sum())
            comp["by_tight_id"]["not_tight"] = int((tm & (d["tightId"] != 1)).sum())
            tail["%s_%s" % (tag, cal)] = comp
    doc["tail_composition"] = tail

    # ---- tight match (dR < 0.01) ----
    tight = {}
    for cal in ("A", "B"):
        for tag, d, masks in (("ttbar", dtt, masks_tt), ("reference", dref, masks_ref)):
            m = masks[cal] & (d["dR"] < 0.01)
            e = block(d, m)
            e["retained_fraction"] = f(m.sum() / max(1, masks[cal].sum()))
            tight["%s_%s" % (tag, cal)] = e
    doc["tight_match_dR_lt_0p01"] = tight
    for cal in ("A", "B"):
        a, b = tight["ttbar_%s" % cal], tight["reference_%s" % cal]
        print("tight %s: tt n=%d s68=%s std=%s fgt=%s | ref n=%d s68=%s std=%s fgt=%s | ratio s68=%s"
              % (cal, a["n"], a["dphi"]["sigma68"], a["std"], a["dphi"]["frac_abs_gt_0p01"],
                 b["n"], b["dphi"]["sigma68"], b["std"], b["dphi"]["frac_abs_gt_0p01"],
                 M.ratio(a["dphi"]["sigma68"], b["dphi"]["sigma68"])), flush=True)

    # ---- caliber B: tight match x |dxy| ----
    doc["caliber_B_tight_x_abs_dxy"] = {}
    for tag, d, m0 in (("ttbar", dtt, masks_tt["B"]), ("reference", dref, masks_ref["B"])):
        rows = []
        for lo, hi, lab in ((0, 0.001, "0-0.001"), (0.001, 0.005, "0.001-0.005"),
                            (0.005, 0.02, "0.005-0.02"), (0.02, 0.05, "0.02-0.05")):
            for tight_tag, tm in (("dR_lt_0.01", d["dR"] < 0.01),
                                  ("dR_ge_0.01", d["dR"] >= 0.01)):
                m = m0 & tm & (d["dxy_abs"] >= lo) & (d["dxy_abs"] < hi)
                e = block(d, m)
                e.update({"label": lab, "tight": tight_tag})
                rows.append(e)
        doc["caliber_B_tight_x_abs_dxy"][tag] = rows
    print("B tight x dxy:", flush=True)
    for tag in ("ttbar", "reference"):
        for e in doc["caliber_B_tight_x_abs_dxy"][tag]:
            if e["n"]:
                print("  %s %-12s %-12s n=%-8d s68=%s fgt=%.5f mean_q=%s"
                      % (tag, e["label"], e["tight"], e["n"], e["dphi"]["sigma68"],
                         e["dphi"]["frac_abs_gt_0p01"], e["qdphi"]["mean"]), flush=True)

    # ---- 2x2: dR (tight/loose) x ambiguity flag ----
    doc["dR_x_ambiguity"] = {}
    for cal in ("A", "B"):
        for tag, d, m0, a in (("ttbar", dtt, masks_tt[cal], att),
                              ("reference", dref, masks_ref[cal], aref)):
            rows = []
            for dr_tag, dm in (("dR_lt_0.01", d["dR"] < 0.01), ("dR_ge_0.01", d["dR"] >= 0.01)):
                for amb_tag, am in (("amb_yes", a["amb_final"]), ("amb_no", ~a["amb_final"])):
                    m = m0 & dm & am
                    e = block(d, m)
                    e.update({"dR": dr_tag, "ambiguity": amb_tag})
                    rows.append(e)
            doc["dR_x_ambiguity"]["%s_%s" % (tag, cal)] = rows
    for key in ("ttbar_B", "ttbar_A"):
        print("2x2 %s:" % key, flush=True)
        for e in doc["dR_x_ambiguity"][key]:
            print("  %-12s %-8s n=%-8d s68=%s fgt=%.5f"
                  % (e["dR"], e["ambiguity"], e["n"], e["dphi"]["sigma68"],
                     e["dphi"]["frac_abs_gt_0p01"]), flush=True)

    # ---- q.dphi by dR (ttbar B), and by tight x dxy ----
    doc["ttbar_B_charge_by_dR"] = []
    for i, lab in enumerate(dr_labels[:-1]):
        lo, hi = dr_edges[i], dr_edges[i + 1]
        m = masks_tt["B"] & (dtt["dR"] >= lo) & (dtt["dR"] < hi)
        q = M.qstats_charge(dtt["dphi"][m], dtt["q"][m])
        doc["ttbar_B_charge_by_dR"].append(
            {"label": lab, "n": int(m.sum()), **{k: q[k] for k in
             ("mean", "sem", "z_mean", "med", "sigma68")}})

    # ---- tail share within dR>=0.01 ----
    doc["summary"] = {}
    for cal in ("A", "B"):
        t = tail["ttbar_%s" % cal]
        n_tail = t["n_tail"]
        n_loose = int((masks_tt[cal] & (dtt["dR"] >= 0.01)).sum())
        doc["summary"]["ttbar_%s" % cal] = {
            "n_tail": n_tail,
            "n_rows_dR_ge_0.01": n_loose,
            "tail_fraction_within_dR_ge_0.01": f(n_tail / max(1, n_loose)),
            "tail_rows_with_dR_ge_0.01": t["by_dR"]["0.01-0.03"] + t["by_dR"]["0.03-0.1"],
            "tail_rows_with_dR_lt_0.01": t["by_dR"]["0-0.001"] + t["by_dR"]["0.001-0.005"] + t["by_dR"]["0.005-0.01"],
            "fraction_of_tail_at_dR_ge_0.01": f((t["by_dR"]["0.01-0.03"] + t["by_dR"]["0.03-0.1"]) / max(1, n_tail)),
            "n_rows_B_retained_by_dR_cut": tight["ttbar_%s" % cal]["n"],
            "retained_fraction_by_dR_cut": tight["ttbar_%s" % cal]["retained_fraction"]}
        print("summary %s: tail=%d loose_rows=%d tail_share_loose=%.4f"
              % (cal, n_tail, n_loose, n_tail / max(1, n_loose)), flush=True)

    doc["elapsed_s"] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(clean(doc), fh, indent=1, ensure_ascii=False, allow_nan=False)
    print("wrote", OUT, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
