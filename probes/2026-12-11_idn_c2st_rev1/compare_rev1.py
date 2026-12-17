# -*- coding: utf-8 -*-
"""Clean-room reconciliation between primary IDN-C2ST and independent IDN-C2ST-REV1 (+ HGBDT)."""
import hashlib
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
PRIM = os.path.join(ROOT, "probes", "2026-12-11_idn_c2st", "idn_c2st.json")
REV1 = os.path.join(HERE, "idn_c2st_rev1.json")


def sha256_file(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def main():
    p = json.load(open(PRIM, encoding="utf-8"))
    r = json.load(open(REV1, encoding="utf-8"))

    print("SHA256 primary:", sha256_file(PRIM))
    print("SHA256 rev1   :", sha256_file(REV1))

    ka = {}
    for k in ("K0_null_true", "K1_gross", "K2_regen", "K3_swap_symmetry"):
        p_ok = bool(p["known_answers"][k]["pass"])
        r_ok = bool(r["known_answers"][k]["pass"])
        ka[k] = {"primary": p_ok, "rev1": r_ok, "agree": p_ok == r_ok}
    print("Known Answers:", json.dumps(ka))

    z_bonf_r = r["config"]["z_bonf"]
    z_sing_r = r["config"]["z_single"]

    inj_rows = {}
    for name in ("I0_true", "I1_narrow_corr", "I1b_narrow_corr09", "I2_charge", "I3_region", "I4_median"):
        pm = p["injections"][name]
        rm = r["injections"][name]["metrics"]
        hg = r["hgbdt_crosscheck"]["inj::" + name]
        inj_rows[name] = {
            "primary_auc": pm["auc"], "primary_z": pm["z_auc"], "primary_bonf": bool(pm["seen_bonf130"]), "primary_single": bool(pm["seen_single"]),
            "rev1_auc": rm["auc"], "rev1_z": rm["z_auc"], "rev1_bonf": bool(r["injections"][name]["seen_bonf"]), "rev1_single": bool(r["injections"][name]["seen_single"]),
            "hgbdt_auc": hg["auc"], "hgbdt_z": hg["z_auc"], "hgbdt_bonf": bool(hg["z_auc"] > z_bonf_r), "hgbdt_single": bool(hg["z_auc"] > z_sing_r),
        }
    hg_g = r["hgbdt_crosscheck"]["inj::GROSS"]
    inj_rows["GROSS"] = {
        "primary_auc": p["known_answers"]["K1_gross"]["auc"], "primary_z": p["known_answers"]["K1_gross"]["z_auc"],
        "rev1_auc": r["known_answers"]["K1_gross"]["metrics"]["auc"], "rev1_z": r["known_answers"]["K1_gross"]["metrics"]["z_auc"],
        "hgbdt_auc": hg_g["auc"], "hgbdt_z": hg_g["z_auc"],
    }
    print("\nInjections:")
    for k, v in inj_rows.items():
        print(f"  {k:<18s} | Prim AUC={v['primary_auc']:.5f} z={v['primary_z']:+6.2f} | REV1 AUC={v['rev1_auc']:.5f} z={v['rev1_z']:+6.2f} | HGBDT AUC={v['hgbdt_auc']:.5f} z={v['hgbdt_z']:+6.2f}")

    p_grp = {(g["arch"], g["training"]): g for g in p["group_summary"]}
    r_grp = {(g["arch"], g["training"]): g for g in r["group_summaries"]}
    assert set(p_grp) == set(r_grp), "Group key mismatch"

    print("\n11 IDN-B5 Groups:")
    all_verdicts_match = True
    grp_cmp = {}
    for key in p_grp:
        pg, rg = p_grp[key], r_grp[key]
        hrep = r["hgbdt_crosscheck"][f"rep::{key[0]}__{key[1]}"]
        p_k = pg["k_seen_bonf130"]
        r_k = rg["k_seen_bonf"]
        same_v = bool(pg["verdict_bonf130"] == rg["verdict_bonf"])
        all_verdicts_match = all_verdicts_match and same_v
        grp_cmp[f"{key[0]}__{key[1]}"] = {
            "n": pg["n"],
            "idn_s1_k": pg["idn_s1_k_seen"],
            "primary_k_bonf": p_k, "rev1_k_bonf": r_k,
            "primary_verdict": pg["verdict_bonf130"], "rev1_verdict": rg["verdict_bonf"], "verdict_agree": same_v,
            "primary_med_auc": pg["auc_median"], "rev1_med_auc": rg["auc_median"],
            "primary_med_z": pg["z_auc_median"], "rev1_med_z": rg["z_median"],
            "hgbdt_rep_auc": hrep["auc"], "hgbdt_rep_z": hrep["z_auc"],
        }
        print(f"  {key[0]:<8s} {key[1]:<12s} n={pg['n']:2d} | Prim {p_k:2d}/{pg['n']} ({pg['verdict_bonf130']:<8s}, med z={pg['z_auc_median']:+6.2f}) | REV1 {r_k:2d}/{pg['n']} ({rg['verdict_bonf']:<8s}, med z={rg['z_median']:+6.2f}) | HGBDT rep z={hrep['z_auc']:+6.2f}")

    p_paired_fa = sum(int(m["c2st"]["seen_bonf130"]) for m in p["models"] if m["training"] != "unpaired")
    r_paired_fa = sum(int(m["seen_bonf"]) for m in r["models"] if m["training"] != "unpaired")
    p_unp_seen = sum(int(m["c2st"]["seen_bonf130"]) for m in p["models"] if m["training"] == "unpaired")
    r_unp_seen = sum(int(m["seen_bonf"]) for m in r["models"] if m["training"] == "unpaired")
    m108_p = p["models"][108]
    m108_r = r["models"][108]

    p_unp_aucs = np.array([m["c2st"]["auc"] for m in p["models"] if m["training"] == "unpaired"])
    r_unp_aucs = np.array([m["metrics"]["auc"] for m in r["models"] if m["training"] == "unpaired"])
    corr_unp = float(np.corrcoef(p_unp_aucs, r_unp_aucs)[0, 1])

    out = {
        "sha256": {"primary_json": sha256_file(PRIM), "rev1_json": sha256_file(REV1)},
        "known_answers": ka,
        "all_11_verdicts_match": all_verdicts_match,
        "paired_false_alarms_bonf": {"primary": p_paired_fa, "rev1": r_paired_fa},
        "unpaired_seen_bonf": {"primary": p_unp_seen, "rev1": r_unp_seen},
        "unpaired_auc_pearson_r": corr_unp,
        "model_108_comparison": {
            "seed": m108_p["seed"],
            "primary": {"best_epoch": m108_p["c2st"]["best_epoch"], "auc": m108_p["c2st"]["auc"], "z_auc": m108_p["c2st"]["z_auc"]},
            "rev1": {"best_epoch": m108_r["metrics"]["best_epoch"], "auc": m108_r["metrics"]["auc"], "z_auc": m108_r["metrics"]["z_auc"]},
        },
        "injections": inj_rows,
        "groups": grp_cmp,
    }
    out_path = os.path.join(HERE, "reconciliation.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    print(f"\nSUMMARY: all_verdicts_match={all_verdicts_match} | paired_FA={p_paired_fa} vs {r_paired_fa} | unpaired_seen={p_unp_seen}/70 vs {r_unp_seen}/70 | r(unpaired AUC)={corr_unp:.4f}")


if __name__ == "__main__":
    main()
