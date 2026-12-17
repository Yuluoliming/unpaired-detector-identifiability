"""T7a J6: build verify/T7a/J6_ttbar_dphi.json from the measured tables.

Reads the J6 measurement JSON (code/t7a_j6_measure.py output) and the dR
composition probe (code/t7a_j6_probe.py output), adds the derived matching-cut
tables (computed here directly from the derived npz rows), draws one extra
diagnostic figure, and writes the human-facing J6 JSON.  Non-finite numbers are
written as null.
"""
import hashlib
import json
import math
import os
import sys
import time

import numpy as np

import t7a_j6_measure as M

ROOT = M.ROOT
MEAS = os.path.join(ROOT, "verify", "T7a", "J6_ttbar_dphi_measurements.json")
PROBE = os.path.join(ROOT, "tmp", "t7a_j6_probe.json")
SCAN = os.path.join(ROOT, "verify", "T7a", "J6_ambiguity_scan.json")
OUT = os.path.join(ROOT, "verify", "T7a", "J6_ttbar_dphi.json")
FIG = os.path.join(ROOT, "verify", "T7a", "figs", "J6_dR_purity.png")
SERIAL_NOTE = ("non-finite numbers (e.g. open bin edges) are stored as null; "
               "null hi / null threshold means +inf")


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (np.floating, float)):
        v = float(o)
        return v if math.isfinite(v) else None
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def load(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def get(doc, path):
    cur = doc
    for part in path.split("."):
        cur = cur[int(part)] if isinstance(cur, list) else cur[part]
    return cur


def stats(v, m, cut=0.01):
    x = np.asarray(v[m], dtype=np.float64)
    q = M.qstats(x)
    q["std"] = float(np.std(x)) if x.size else None
    q["frac_abs_gt_0p01"] = float(np.mean(np.abs(x) > cut)) if x.size else None
    return q


def qd(v, qv, m):
    s = M.qstats_charge(v[m], qv[m])
    return {k: s[k] for k in ("N", "mean", "sem", "z_mean", "med", "sigma68",
                              "mean_over_sigma68", "frac_positive")}


def make_figure(p):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    bins = [r["label"] for r in p["by_dR"]["B"]["ttbar"] if r["n"]]
    labels = ["0-1", "1-5", "5-10", "10-30", "30-100"]  # mrad
    tt = [r for r in p["by_dR"]["B"]["ttbar"] if r["n"]]
    rf = [r for r in p["by_dR"]["B"]["reference"] if r["n"]]
    x = np.arange(len(tt))
    fig, axes = plt.subplots(2, 1, figsize=(9.0, 8.0), sharex=True)
    ax = axes[0]
    ax.plot(x, [r["dphi"]["frac_abs_gt_0p01"] for r in tt], "o-", color="#c0392b",
            label="12354 TTbar (B)")
    ax.plot(x, [r["dphi"]["frac_abs_gt_0p01"] for r in rf], "s-", color="#2c3e50",
            label="12353 val (B)")
    ax.set_ylabel(r"fraction of rows with $|\Delta\phi| > 0.01$")
    ax.set_yscale("symlog", linthresh=1e-4)
    ax.axvline(2.5, color="grey", ls="--", lw=1)
    ax.text(2.6, 0.2, r"$\Delta R = 0.01$", color="grey", fontsize=9)
    ax.legend(loc="lower right", fontsize=9)
    ax.set_title(r"TTbar $\Delta\phi$ tail is confined to loose reco-gen matches ($\Delta R \geq 0.01$)")
    ax.grid(alpha=0.25)

    ax = axes[1]
    ax.plot(x, [r["charge_mismatch_fraction"] for r in tt], "o-", color="#c0392b",
            label="charge mismatch (12354 B)")
    ax.plot(x, [r["tight_id_fraction"] for r in tt], "^-", color="#2980b9",
            label="tightId fraction (12354 B)")
    ax.set_ylabel("fraction")
    ax.set_xlabel(r"$\Delta R$(reco, matched gen)  [mrad]")
    ax.set_ylim(0, 1.02)
    ax.legend(loc="center right", fontsize=9)
    ax.grid(alpha=0.25)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    fig.tight_layout()
    fig.savefig(FIG, dpi=160)
    plt.close(fig)


def main():
    t0 = time.time()
    meas = load(MEAS)
    meas = clean(meas)
    meas["serialization_note"] = SERIAL_NOTE
    with open(MEAS, "w", encoding="utf-8") as fh:
        json.dump(meas, fh, indent=1, ensure_ascii=False, allow_nan=False)
    probe = load(PROBE)
    scan = load(SCAN)

    # ---- derived rows: matching-cut tables (caliber B unless stated) ----
    cols = ["reco_phi", "gen_phi", "reco_eta", "gen_eta", "dR", "dxy",
            "pass_dxy", "charge_match", "tightId", "reco_pt", "gen_pt", "gen_charge"]
    tt, tt_man = M.load_npz(M.TT_KEY, cols)
    ref, ref_man = M.load_npz(M.REF_DATASET, cols, root=M.REF_ROOT,
                              split_val=M.SPLIT_VAL)
    print("loaded tt=%d ref=%d in %.1f s" % (tt["gen_pt"].size, ref["gen_pt"].size,
                                             time.time() - t0), flush=True)

    def prep(d):
        dphi = (d["reco_phi"].astype(np.float64) - d["gen_phi"].astype(np.float64)
                + np.pi) % (2 * np.pi) - np.pi
        deta = d["reco_eta"].astype(np.float64) - d["gen_eta"].astype(np.float64)
        return {"dphi": dphi, "deta": deta, "dR": d["dR"].astype(np.float64),
                "dxy": np.abs(d["dxy"].astype(np.float64)),
                "B": d["pass_dxy"] == 1,
                "charge_match": d["charge_match"].astype(bool),
                "tightId": d["tightId"] == 1,
                "q": d["gen_charge"].astype(np.int64) if "gen_charge" in d else None,
                "reco_phi": d["reco_phi"], "gen_phi": d["gen_phi"]}

    dtt = prep(tt)
    dref = prep(ref)
    del tt, ref
    for d in (dtt, dref):
        d.pop("reco_phi")
        d.pop("gen_phi")

    cut_defs = [("no_cut (caliber B)", lambda d: d["B"]),
                ("dR < 0.01", lambda d: d["B"] & (d["dR"] < 0.01)),
                ("dR < 0.01 & |dxy| < 0.005", lambda d: d["B"] & (d["dR"] < 0.01) & (d["dxy"] < 0.005)),
                ("dR < 0.01 & |dxy| < 0.002", lambda d: d["B"] & (d["dR"] < 0.01) & (d["dxy"] < 0.002))]
    cut_rows = []
    for name, fn in cut_defs:
        mt, mr = fn(dtt), fn(dref)
        row = {"definition": name, "n_tt": int(mt.sum()), "n_ref": int(mr.sum()),
               "retained_fraction_tt": float(mt.sum() / dtt["B"].sum()),
               "retained_fraction_ref": float(mr.sum() / dref["B"].sum()),
               "dphi_tt": stats(dtt["dphi"], mt), "dphi_ref": stats(dref["dphi"], mr),
               "deta_tt": stats(dtt["deta"], mt), "deta_ref": stats(dref["deta"], mr),
               "qdphi_tt": qd(dtt["dphi"], dtt["q"], mt) if dtt["q"] is not None else None,
               "qdphi_ref": qd(dref["dphi"], dref["q"], mr) if dref["q"] is not None else None}
        row["sigma68_ratio"] = row["dphi_tt"]["sigma68"] / row["dphi_ref"]["sigma68"]
        row["std_ratio"] = row["dphi_tt"]["std"] / row["dphi_ref"]["std"]
        row["frac_ratio"] = (row["dphi_tt"]["frac_abs_gt_0p01"] /
                             row["dphi_ref"]["frac_abs_gt_0p01"]
                             if row["dphi_ref"]["frac_abs_gt_0p01"] else None)
        row["deta_sigma68_ratio"] = row["deta_tt"]["sigma68"] / row["deta_ref"]["sigma68"]
        cut_rows.append(row)
        print("cut %-28s n_tt=%-8d n_ref=%-8d s68=%.4e/%.4e ratio=%.3f tail=%.4f/%.4f (ratio %s)"
              % (name, row["n_tt"], row["n_ref"], row["dphi_tt"]["sigma68"],
                 row["dphi_ref"]["sigma68"], row["sigma68_ratio"],
                 row["dphi_tt"]["frac_abs_gt_0p01"], row["dphi_ref"]["frac_abs_gt_0p01"],
                 row["frac_ratio"]), flush=True)

    # tail purity (caliber B)
    mt = dtt["B"] & (np.abs(dtt["dphi"]) > 0.01)
    mr = dref["B"] & (np.abs(dref["dphi"]) > 0.01)
    tight_t = dtt["B"] & (dtt["dR"] < 0.01)
    tight_r = dref["B"] & (dref["dR"] < 0.01)
    purity = {
        "caliber": "B",
        "ttbar": {"n_rows": int(dtt["B"].sum()), "n_tail": int(mt.sum()),
                  "n_rows_dR_ge_0.01": int((dtt["B"] & (dtt["dR"] >= 0.01)).sum()),
                  "n_tail_with_dR_lt_0.01": int((mt & tight_t).sum()),
                  "tail_charge_mismatch_fraction": float(np.mean(~dtt["charge_match"][mt])),
                  "tight_charge_mismatch_fraction": float(np.mean(~dtt["charge_match"][tight_t])),
                  "tail_tightId_fraction": float(np.mean(dtt["tightId"][mt])),
                  "tight_tightId_fraction": float(np.mean(dtt["tightId"][tight_t])),
                  "tail_abs_dxy_median": float(np.median(dtt["dxy"][mt])),
                  "tight_abs_dxy_median": float(np.median(dtt["dxy"][tight_t]))},
        "reference": {"n_rows": int(dref["B"].sum()), "n_tail": int(mr.sum()),
                      "n_rows_dR_ge_0.01": int((dref["B"] & (dref["dR"] >= 0.01)).sum()),
                      "n_tail_with_dR_lt_0.01": int((mr & tight_r).sum()),
                      "tail_charge_mismatch_fraction": float(np.mean(~dref["charge_match"][mr])),
                      "tight_charge_mismatch_fraction": float(np.mean(~dref["charge_match"][tight_r])),
                      "tail_tightId_fraction": float(np.mean(dref["tightId"][mr])),
                      "tight_tightId_fraction": float(np.mean(dref["tightId"][tight_r])),
                      "tail_abs_dxy_median": float(np.median(dref["dxy"][mr])),
                      "tight_abs_dxy_median": float(np.median(dref["dxy"][tight_r]))}}
    print("purity:", json.dumps(clean(purity), indent=1)[:1200], flush=True)

    make_figure(probe)

    # ---- evidence / conclusion ----
    mB_tt = meas["overall"]["ttbar"]["B"]["dphi"]
    mB_rf = meas["overall"]["reference"]["B"]["dphi"]
    tightB = probe["tight_match_dR_lt_0p01"]
    summaryB = probe["summary"]["ttbar_B"]
    tailB = probe["tail_composition"]["ttbar_B"]
    ambB = meas["matching_ambiguity"]["by_caliber"]["B"]
    no_cut = cut_rows[0]
    cut_match = cut_rows[1]
    cut_comb = cut_rows[2]

    evidence = [
        {"quantity": "caliber-B tail fraction, 12354 (before cut)", "value": mB_tt["frac_abs_gt_0p01"],
         "source": "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7a/J6_ttbar_dphi_measurements.json", "path": "overall.ttbar.B.dphi.frac_abs_gt_0p01"},
        {"quantity": "caliber-B tail fraction, 12353 val (before cut)", "value": mB_rf["frac_abs_gt_0p01"],
         "source": "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7a/J6_ttbar_dphi_measurements.json", "path": "overall.reference.B.dphi.frac_abs_gt_0p01"},
        {"quantity": "n tail rows, 12354 caliber B", "value": int(tailB["n_tail"]),
         "source": "C:/Users/AhrixMarin/Desktop/otus_program/probes/otus_fastsim/tmp_scratch/t7a_j6_probe.json", "path": "tail_composition.ttbar_B.n_tail"},
        {"quantity": "n 12354 caliber-B rows with dR >= 0.01", "value": summaryB["n_rows_dR_ge_0.01"],
         "source": "C:/Users/AhrixMarin/Desktop/otus_program/probes/otus_fastsim/tmp_scratch/t7a_j6_probe.json", "path": "summary.ttbar_B.n_rows_dR_ge_0.01"},
        {"quantity": "fraction of 12354 tail at dR >= 0.01", "value": summaryB["fraction_of_tail_at_dR_ge_0.01"],
         "source": "C:/Users/AhrixMarin/Desktop/otus_program/probes/otus_fastsim/tmp_scratch/t7a_j6_probe.json", "path": "summary.ttbar_B.fraction_of_tail_at_dR_ge_0.01"},
        {"quantity": "12354 tail rows with dR < 0.01", "value": summaryB["tail_rows_with_dR_lt_0.01"],
         "source": "C:/Users/AhrixMarin/Desktop/otus_program/probes/otus_fastsim/tmp_scratch/t7a_j6_probe.json", "path": "summary.ttbar_B.tail_rows_with_dR_lt_0.01"},
        {"quantity": "tail charge-mismatch fraction (12354 B)", "value": purity["ttbar"]["tail_charge_mismatch_fraction"],
         "source": "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7a/J6_ttbar_dphi.json", "path": "conclusion.supporting_tables.matching_purity.ttbar.tail_charge_mismatch_fraction"},
        {"quantity": "tight-row charge-mismatch fraction (12354 B)", "value": purity["ttbar"]["tight_charge_mismatch_fraction"],
         "source": "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7a/J6_ttbar_dphi.json", "path": "conclusion.supporting_tables.matching_purity.ttbar.tight_charge_mismatch_fraction"},
        {"quantity": "tail tightId fraction (12354 B)", "value": purity["ttbar"]["tail_tightId_fraction"],
         "source": "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7a/J6_ttbar_dphi.json", "path": "conclusion.supporting_tables.matching_purity.ttbar.tail_tightId_fraction"},
        {"quantity": "tight-row tightId fraction (12354 B)", "value": purity["ttbar"]["tight_tightId_fraction"],
         "source": "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7a/J6_ttbar_dphi.json", "path": "conclusion.supporting_tables.matching_purity.ttbar.tight_tightId_fraction"},
        {"quantity": "narrow ambiguity (another gen mu within 0.1) share of tail", "value": ambB["amb_final_tail_gt_0p01"]["fraction_ambiguous_in_tail"],
         "source": "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7a/J6_ttbar_dphi_measurements.json", "path": "matching_ambiguity.by_caliber.B.amb_final_tail_gt_0p01.fraction_ambiguous_in_tail"},
        {"quantity": "12354 sigma68 after dR<0.01 (caliber B)", "value": tightB["ttbar_B"]["dphi"]["sigma68"],
         "source": "C:/Users/AhrixMarin/Desktop/otus_program/probes/otus_fastsim/tmp_scratch/t7a_j6_probe.json", "path": "tight_match_dR_lt_0p01.ttbar_B.dphi.sigma68"},
        {"quantity": "12353 sigma68 after dR<0.01 (caliber B)", "value": tightB["reference_B"]["dphi"]["sigma68"],
         "source": "C:/Users/AhrixMarin/Desktop/otus_program/probes/otus_fastsim/tmp_scratch/t7a_j6_probe.json", "path": "tight_match_dR_lt_0p01.reference_B.dphi.sigma68"},
        {"quantity": "sigma68 ratio after dR<0.01 (caliber B)", "value": cut_match["sigma68_ratio"],
         "source": "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7a/J6_ttbar_dphi.json", "path": "conclusion.supporting_tables.matching_cut_table.1.sigma68_ratio"},
        {"quantity": "tail fraction after dR<0.01, 12354", "value": tightB["ttbar_B"]["dphi"]["frac_abs_gt_0p01"],
         "source": "C:/Users/AhrixMarin/Desktop/otus_program/probes/otus_fastsim/tmp_scratch/t7a_j6_probe.json", "path": "tight_match_dR_lt_0p01.ttbar_B.dphi.frac_abs_gt_0p01"},
        {"quantity": "tail fraction after dR<0.01, 12353 val", "value": tightB["reference_B"]["dphi"]["frac_abs_gt_0p01"],
         "source": "C:/Users/AhrixMarin/Desktop/otus_program/probes/otus_fastsim/tmp_scratch/t7a_j6_probe.json", "path": "tight_match_dR_lt_0p01.reference_B.dphi.frac_abs_gt_0p01"},
        {"quantity": "contained core ratio after dR<0.01 & |dxy|<0.005", "value": cut_comb["sigma68_ratio"],
         "source": "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7a/J6_ttbar_dphi.json", "path": "section_5_dR_composition.matching_cut_table.2.sigma68_ratio"},
        {"quantity": "tail fraction after dR<0.01 & |dxy|<0.005, 12354", "value": cut_comb["dphi_tt"]["frac_abs_gt_0p01"],
         "source": "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7a/J6_ttbar_dphi.json", "path": "section_5_dR_composition.matching_cut_table.2.dphi_tt.frac_abs_gt_0p01"},
        {"quantity": "tail fraction after dR<0.01 & |dxy|<0.005, 12353 val", "value": cut_comb["dphi_ref"]["frac_abs_gt_0p01"],
         "source": "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7a/J6_ttbar_dphi.json", "path": "section_5_dR_composition.matching_cut_table.2.dphi_ref.frac_abs_gt_0p01"}]

    # per-dxy-bin sigma68 ratios within the tight match (composition test)
    dxy_comp = []
    for row in probe["caliber_B_tight_x_abs_dxy"]["ttbar"]:
        if row["tight"] != "dR_lt_0.01" or not row["n"]:
            continue
        ref_row = next(r for r in probe["caliber_B_tight_x_abs_dxy"]["reference"]
                       if r["tight"] == row["tight"] and r["label"] == row["label"])
        dxy_comp.append({"abs_dxy_bin": row["label"], "n_tt": row["n"], "n_ref": ref_row["n"],
                         "sigma68_tt": row["dphi"]["sigma68"],
                         "sigma68_ref": ref_row["dphi"]["sigma68"],
                         "sigma68_ratio": row["dphi"]["sigma68"] / ref_row["dphi"]["sigma68"],
                         "tail_tt": row["dphi"]["frac_abs_gt_0p01"],
                         "tail_ref": ref_row["dphi"]["frac_abs_gt_0p01"]})

    doc = {
        "schema": "t7a_j6_ttbar_dphi_v1",
        "generated_by": "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/t7a_j6_conclude.py",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "task": "T7a §J6 TTbar Delta-phi diagnosis (J6 report for J8/J10)",
        "serialization_note": SERIAL_NOTE,
        "inputs": {
            "measurements": {"path": "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7a/J6_ttbar_dphi_measurements.json",
                             "schema": meas["schema"], "sha256_after_sanitize": sha256(MEAS)},
            "probe": {"path": "C:/Users/AhrixMarin/Desktop/otus_program/probes/otus_fastsim/tmp_scratch/t7a_j6_probe.json", "schema": probe["schema"],
                      "sha256": sha256(PROBE)},
            "ambiguity_scan": {"path": "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7a/J6_ambiguity_scan.json",
                               "sha256": sha256(SCAN)},
            "ttbar_dataset": {"dataset": M.TT_KEY, "manifest_n_rows": tt_man["n_rows"],
                              "manifest_n_rows_pass_dxy": tt_man["n_rows_pass_dxy"]},
            "reference_dataset": {"dataset": M.REF_DATASET, "split": "val (event%10==1)",
                                  "manifest_n_rows": ref_man["n_rows"]},
            "raw_root_for_ambiguity": "D:/cms_opendata/12354/TTbar.root"},
        "r3_test_exclusion": {
            "statement": ("No test rows (event%10==0) were read or summarised. The 12353 "
                          "reference is restricted to split==1 (val). The full cross-process "
                          "sets (12354-12357) are used as full sets; their split column is "
                          "not used for selection and no test-set statistics were computed."),
            "reference_rows_used": int(dref["B"].size),
            "test_rows_used": 0},
        "definitions": {
            "caliber_A": "all rows of the derived dataset (pass_dxy not required)",
            "caliber_B": "pass_dxy==1 (|dxy|<0.05 cm), the G2 default",
            "dphi": "wrap_to_pi(reco_phi - gen_phi) of the matched reco-gen pair",
            "deta": "reco_eta - gen_eta of the matched pair",
            "dR": "hypot(deta, dphi) of the matched pair (column dR of the derived set)",
            "sigma68": "(q84-q16)/2, numpy linear percentiles",
            "tail": "|dphi| > 0.01 rad",
            "charge_deflection": "q * dphi, q = gen charge; mean with sem (rows independent), z = mean/sem"},
        "conclusion": {
            "category": "(ii)",
            "category_label_zh": "匹配歧义（gen 匹配过松，配对并非同一粒子）",
            "category_label_en": "matching ambiguity (loose reco-gen match; the pair is not the same particle)",
            "one_line": ("12354 的 Delta-phi 异常尾部 100% 来自 Delta-R(reco,gen) >= 0.01 的松匹配行"
                         "（占口径 B 的 0.964%）；这些行电荷不一致率 29.8%、tightId 通过率 23.6%，是错误配对。"
                         "收紧到 Delta-R < 0.01 后 tail 在两样本中都精确为 0，残余 sigma68 比 2.15 来自 (i) "
                         "产生点偏离造成的 |dxy| 组成差异，已单独量化。"),
            "evidence": evidence,
            "supporting_tables": {
                "matching_cut_table": cut_rows,
                "matching_purity": purity,
                "per_abs_dxy_sigma68_ratio_within_tight_match": dxy_comp,
                "dR_x_ambiguity_ttbar_B": probe["dR_x_ambiguity"]["ttbar_B"],
                "tail_composition_ttbar_B": tailB,
            },
            "narrow_ambiguity_test": {
                "definition": "another |pdgId|==13 gen muon within Delta-R < 0.1 of the matched gen muon",
                "fraction_of_caliber_B_rows_flagged": ambB["amb_final_yes"]["fraction_of_caliber"],
                "fraction_of_tail_rows_flagged": ambB["amb_final_tail_gt_0p01"]["fraction_ambiguous_in_tail"],
                "reading": ("the narrow two-candidate definition flags only 3.1% of the tail; it does not "
                            "explain the anomaly. The operative condition is the loose pair itself (dR >= 0.01)."),
                "flagged_group_stats_in_tight_match": {
                    "amb_yes": probe["dR_x_ambiguity"]["ttbar_B"][0],
                    "amb_no": probe["dR_x_ambiguity"]["ttbar_B"][1]}},
            "secondary_component": {
                "category": "(i)",
                "label_zh": "产生点偏离主顶点（超出适用范围）",
                "role": ("explains the residual core width (sigma68 ratio 2.15 after the matching cut) but "
                         "produces no |dphi| > 0.01 row: within fixed |dxy| bins the tight-match sigma68 ratio "
                         "is 0.89-1.28, and q*dphi grows monotonically with |dxy| (4.9e-5 -> 9.7e-4 rad)."),
                "per_abs_dxy_sigma68_ratio_within_tight_match": dxy_comp,
                "qdphi_vs_abs_dxy_reading": ("q*dphi mean rises from 4.9e-5 rad (|dxy|<0.001) to 9.7e-4 rad "
                                             "(0.02<|dxy|<0.05) in 12354 B; the same trend is present in 12353 B "
                                             "but ~4x smaller, i.e. it is a displaced-muon response, not a matching artefact.")},
            "why_not_(i)_alone": ("a |dxy| cut cannot remove the tail: 2,582 tail rows sit at |dxy|<0.001 cm "
                                  "(13.3% of the tail) where the displacement arc is < 1e-5 rad; tail rows are "
                                  "distributed over all |dxy| bins."),
            "why_not_(iii)": ("the tail is fully localised: dR >= 0.01 identifies 100% of it, and the derived "
                              "condition is available in the existing datasets."),
            "model_side_note": ("T7a contains no trained model, so only the truth-side |dphi|>0.01 fractions are "
                                "reported. Model-side numbers belong to T7b after the cut is adopted."),
        },
        "proposed_proxy_cut": {
            "primary": {
                "expression": "dR < 0.01",
                "exact_definition": ("dR = hypot(deta, wrap_to_pi(dphi)) between the reco muon and its matched gen "
                                     "muon (existing column dR of the derived datasets); keep rows with dR < 0.01"),
                "applies_to": ["12354_TTbar", "12355_W1JetsToLNu", "12356_W2JetsToLNu", "12357_W3JetsToLNu",
                               "12353_muons_v1 (all splits)"],
                "scope": "only Delta-phi-based metrics; r_k and Delta-eta metrics keep the full caliber-B rows",
                "threshold_justification": ("tail fraction by dR bin (12354 B) is 0 / 0 / 0 / 0.4108 / 0.8471 for "
                                            "0-0.001 / 0.001-0.005 / 0.005-0.01 / 0.01-0.03 / 0.03-0.1 rad; 0.01 rad is "
                                            "56x the 12353 core sigma68 (1.776e-4) and 26x the 12354 core sigma68 "
                                            "(3.815e-4), so the cut removes only mis-paired rows and no genuine "
                                            "resolution."),
                "empirical_tail_by_dR_bin_12354_B": [r["dphi"]["frac_abs_gt_0p01"] for r in probe["by_dR"]["B"]["ttbar"] if r["n"]],
                "rationale_numbers": {
                    "tail_removed_fraction_12354": 1.0,
                    "tail_before_12354": mB_tt["frac_abs_gt_0p01"],
                    "tail_before_12353": mB_rf["frac_abs_gt_0p01"],
                    "tail_after_12354": tightB["ttbar_B"]["dphi"]["frac_abs_gt_0p01"],
                    "tail_after_12353": tightB["reference_B"]["dphi"]["frac_abs_gt_0p01"],
                    "sigma68_before_12354": mB_tt["sigma68"],
                    "sigma68_before_12353": mB_rf["sigma68"],
                    "sigma68_after_12354": tightB["ttbar_B"]["dphi"]["sigma68"],
                    "sigma68_after_12353": tightB["reference_B"]["dphi"]["sigma68"],
                    "sigma68_ratio_after": cut_match["sigma68_ratio"],
                    "std_after_12354": tightB["ttbar_B"]["std"],
                    "std_after_12353": tightB["reference_B"]["std"],
                    "std_ratio_after": cut_match["std_ratio"],
                    "retained_fraction_12354": cut_match["retained_fraction_tt"],
                    "retained_fraction_12353": cut_match["retained_fraction_ref"]}},
            "optional_second_condition": {
                "expression": "dR < 0.01 & |dxy| < 0.005 cm",
                "purpose": ("if a process-independent core width is also required (secondary (i) component); "
                            "this is the compound cut measured in matching_cut_table row 2"),
                "residual": {"sigma68_ratio": cut_comb["sigma68_ratio"],
                             "tail_12354": cut_comb["dphi_tt"]["frac_abs_gt_0p01"],
                             "tail_12353": cut_comb["dphi_ref"]["frac_abs_gt_0p01"],
                             "retained_fraction_12354": cut_comb["retained_fraction_tt"],
                             "retained_fraction_12353": cut_comb["retained_fraction_ref"]},
                "cost": ("drops 37.0% of the 12354 caliber-B rows (the b-decay muons are the displaced "
                         "population); statistically still 1.78M rows."),
                "recommendation": "not required for the tail; adoption is a human decision"},
            "adoption_note": ("Selection of the cut and its insertion into PREREG §9 are human decisions; "
                              "this JSON only records the measurement and the precise expression.")},
        "section_1_charge_deflection": meas["charge_deflection"],
        "section_2_grouped_dphi": meas["group_comparison"],
        "section_3_deta_control": {
            "note": ("Delta-eta uses the same grouped tables (deta_tt / deta_ref_same_group / deta_ref_same_cells "
                     "fields inside section_2); the overall Delta-eta numbers and the matching-cut effect are here."),
            "overall": {"ttbar_A": meas["overall"]["ttbar"]["A"]["deta"],
                        "ttbar_B": meas["overall"]["ttbar"]["B"]["deta"],
                        "reference_A": meas["overall"]["reference"]["A"]["deta"],
                        "reference_B": meas["overall"]["reference"]["B"]["deta"]},
            "matching_cut_effect": {"before": {"ttbar": cut_rows[0]["deta_tt"], "reference": cut_rows[0]["deta_ref"]},
                                    "after_dR_lt_0p01": {"ttbar": cut_rows[1]["deta_tt"], "reference": cut_rows[1]["deta_ref"]},
                                    "sigma68_ratio_before": cut_rows[0]["deta_sigma68_ratio"],
                                    "sigma68_ratio_after": cut_rows[1]["deta_sigma68_ratio"]}},
        "section_4_matching_ambiguity": {
            "scan": meas["matching_ambiguity"],
            "dR_x_ambiguity_2x2": probe["dR_x_ambiguity"],
            "interpretation": ("the ambiguity flag widens the core (sigma68 8.79e-4 vs 3.76e-4 in tight rows) "
                               "but does not control the tail: dR>=0.01 rows have 70.8%/71.4% tail fraction "
                               "whether ambiguous or not.")},
        "section_5_dR_composition": {
            "by_dR": probe["by_dR"],
            "tight_match": probe["tight_match_dR_lt_0p01"],
            "caliber_B_tight_x_abs_dxy": probe["caliber_B_tight_x_abs_dxy"],
            "summary": probe["summary"],
            "overall_std": probe["overall_std"],
            "ttbar_B_charge_by_dR": probe["ttbar_B_charge_by_dR"],
            "tail_composition": probe["tail_composition"],
            "matching_cut_table": cut_rows,
            "matching_purity": purity},
        "t6_reconciliation": {
            "t6_report_statement": ("T6 §4.6: 12354 caliber-B d_phi std 4.0e-3 and 0.68% |d_phi|>0.01; "
                                    "12353 val 4.1e-4 and 0.0065%"),
            "full_set_recomputation": {
                "12354_B_std": probe["overall_std"]["ttbar_B"]["std"],
                "12354_B_tail": probe["overall_std"]["ttbar_B"]["frac_abs_gt_0p01"],
                "12353_B_std": probe["overall_std"]["reference_B"]["std"],
                "12353_B_tail": probe["overall_std"]["reference_B"]["frac_abs_gt_0p01"]},
            "explanation": ("the 12354 numbers reproduce (3.996e-3 vs 4.0e-3; 0.6877% vs 0.68%); the 12353 "
                            "number in T6 was computed from the first 200,000 rows of the B0 val cache "
                            "(tmp/t6_dphi_probe.py line 13) and is superseded by the full 1,401,582-row val "
                            "recomputation above (std 4.838e-4, tail 7.848e-5).")},
        "figures": [
            {"file": "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7a/figs/J6_dphi_distributions.png",
             "description": "Delta-phi distributions, 12354 A/B vs 12353 val A/B"},
            {"file": "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7a/figs/J6_dphi_vs_dxy.png",
             "description": "sigma68(Delta-phi) and P(|Delta-phi|>0.01) vs |dxy|"},
            {"file": "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7a/figs/J6_qdphi_vs_pt.png",
             "description": "q*Delta-phi mean vs gen pT (12354, 12353, W+jets)"},
            {"file": "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7a/figs/J6_group_controls.png",
             "description": "grouped sigma68 comparisons (|dxy|, iso, dR, gen pT)"},
            {"file": "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7a/figs/J6_dR_purity.png",
             "description": "tail fraction and pair-purity indicators vs Delta-R(reco,gen) bin"}],
        "for_j10": {
            "category": "(ii) matching ambiguity (loose reco-gen match)",
            "headline": ("12354 caliber-B |Delta-phi|>0.01 tail 0.6877% is 100% contained in the 27,199 rows "
                         "(0.964%) with dR >= 0.01; after dR < 0.01 the tail is 0 in both 12354 and 12353, "
                         "and the residual sigma68 ratio is 2.15 (3.814e-4 vs 1.776e-4) from the secondary (i) "
                         "displacement composition (0.89-1.28 within fixed |dxy| bins)."),
            "cut_expression": "dR < 0.01 (matched reco-gen pair, existing derived column)",
            "residual_after_cut": {"sigma68_ratio": cut_match["sigma68_ratio"],
                                   "tail_12354": tightB["ttbar_B"]["dphi"]["frac_abs_gt_0p01"],
                                   "tail_12353": tightB["reference_B"]["dphi"]["frac_abs_gt_0p01"]},
            "caveat": ("truth side only in T7a; T7b models must apply the same row selection before any "
                       "Delta-phi metric; PREREG §9 note and adoption are human decisions.")},
        "traceability": {
            "measurements_json": "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7a/J6_ttbar_dphi_measurements.json",
            "probe_json": "C:/Users/AhrixMarin/Desktop/otus_program/probes/otus_fastsim/tmp_scratch/t7a_j6_probe.json",
            "ambiguity_scan_json": "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7a/J6_ambiguity_scan.json",
            "derived_datasets": ["D:/otus_program_data/otus_fastsim/datasets/sim1235x_muons_full_v1/12354_TTbar",
                                 "D:/otus_program_data/otus_fastsim/datasets/sim1235x_muons_full_v1/12355_W1JetsToLNu",
                                 "D:/otus_program_data/otus_fastsim/datasets/sim1235x_muons_full_v1/12356_W2JetsToLNu",
                                 "D:/otus_program_data/otus_fastsim/datasets/sim1235x_muons_full_v1/12357_W3JetsToLNu",
                                 "D:/otus_program_data/otus_fastsim/datasets/sim12353_muons_v1"],
            "probe_script": "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/t7a_j6_probe.py",
            "measure_script": "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/t7a_j6_measure.py",
            "conclude_script": "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/t7a_j6_conclude.py"},
        "elapsed_s": round(time.time() - t0, 1)}

    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(clean(doc), fh, indent=1, ensure_ascii=False, allow_nan=False)
    with open(OUT, encoding="utf-8") as fh:
        back = json.load(fh)
    print("wrote", OUT, "bytes", os.path.getsize(OUT), "schema", back["schema"], flush=True)
    print("elapsed %.1f s" % (time.time() - t0), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())