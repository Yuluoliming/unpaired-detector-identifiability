"""Aggregate the Round 8 FSR self-consistency test (I6).

Reads the three FSR-trained network closures and soft-estimator reruns, the
nominal and variant FSR family fits, per-seed held-out rows recovered by
code/ml/fsr_family_rows_round8.py, and the two Fisher re-evaluations.  Writes
results/ml/fsr_consistent_round8.json plus a short Markdown table.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ML = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml"
REGIONS = ("jpsi", "psi2s", "ups1s")
HELDOUT = ("psi2s", "ups1s")
DELIVERED_LOSS = 9.2e-4


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def holdout_stats(rows, key):
    vals = [r[key] for r in rows if r.get(key) is not None]
    if not vals:
        return {"n": 0}
    arr = np.asarray(vals, dtype=float)
    dev = np.abs(arr - 1.0)
    lr = np.abs(np.log(arr))
    return {"n": int(arr.size), "pass": int(np.sum(dev <= 0.10)),
            "pass_fraction": float(np.mean(dev <= 0.10)),
            "median_abs_log": float(np.median(lr)),
            "mean_log_sq": float(np.mean(lr ** 2))}


def network_seed(tag):
    fit = load(ML / f"fit_report_{tag}.json")
    hist = load(ML / f"fit_history_{tag}.json")
    closure = load(ML / f"{tag}_closure" / "hist_validation.json")
    soft_path = ML / f"{tag}_soft_closure.json"
    soft = load(soft_path) if soft_path.exists() else None
    hist_rows = [r for reg in HELDOUT for r in closure["regions"][reg]["rows"]]
    soft_rows = []
    if soft:
        soft_rows = [r for r in soft["rows"] if r["region"] in HELDOUT]
    per_bin = fit.get("per_bin", [])
    ratios = [b["sigma_sim"] / b["sigma_meas"] for b in per_bin
              if b.get("sigma_meas")]
    resid = np.abs(np.asarray(ratios) - 1.0) * 100 if ratios else np.array([])
    losses = [h["loss"] for h in hist["history"] if 600 <= h["step"] <= 660]
    minloss = min(losses) if losses else min(h["loss"] for h in hist["history"])
    return {
        "tag": tag,
        "checkpoint": f"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/neural_response_{tag}.pt",
        "checkpoint_sha256": sha256(ML / f"neural_response_{tag}.pt"),
        "final_loss": fit.get("final_loss"),
        "min_loss_steps_600_660": float(minloss),
        "min_loss_over_delivered": float(minloss / DELIVERED_LOSS),
        "wall_s": fit.get("wall_s"),
        "truth_mass_dev_GeV": fit.get("truth_mass_dev_GeV"),
        "training_residual_median_pct": float(np.median(resid)) if resid.size else None,
        "training_residual_max_pct": float(np.max(resid)) if resid.size else None,
        "closure": {"n_pass": closure["overall_primary"]["n_pass"],
                    "n": closure["overall_primary"]["n_bins"],
                    "regions": {r: {"n_pass": closure["regions"][r]["n_pass"],
                                    "n": closure["regions"][r]["n_bins"],
                                    "median_ratio": closure["regions"][r]["median_ratio"]}
                                for r in REGIONS}},
        "soft_closure": None if soft is None else {
            "pass_fit_fit": soft["closure"]["ratio_fit_fit"]["n_pass"],
            "pass_soft_fit": soft["closure"]["ratio_soft_fit"]["n_pass"],
            "median_ratio_soft_fit": soft["closure"]["ratio_soft_fit"]["median_ratio"]},
        "heldout_hist": holdout_stats(hist_rows, "ratio"),
        "heldout_soft": holdout_stats(soft_rows, "ratio_soft_fit"),
    }


def family_summary(doc, rows_doc):
    out = {
        "family": doc.get("protocol"),
        "table1": doc.get("table1_family"),
        "per_seed_stats": {"soft": doc.get("soft"), "hist": doc.get("hist")},
        "fits": doc.get("fits"),
        "paired": doc.get("paired"),
        "seeds": [],
    }
    by_seed = {int(s["seed"]): s["rows"] for s in rows_doc["seeds"]}
    for fit in doc.get("fits", []):
        seed = int(fit["seed"])
        rows = by_seed.get(seed, [])
        out["seeds"].append({
            "seed": seed,
            "params": fit["params"],
            "loss_per_cell": fit.get("loss_per_cell"),
            "train_residual_median_pct": fit.get("train_residual_median_pct"),
            "train_residual_max_pct": fit.get("train_residual_max_pct"),
            "soft": holdout_stats(rows, "soft_fit"),
            "hist": holdout_stats(rows, "hist_fit"),
        })
    return out


def pick_network(records, key, stat):
    # representative run: median pass count, tie broken by smaller mean log^2
    field = "heldout_" + key
    order = sorted(range(len(records)),
                   key=lambda i: (records[i][field]["pass"],
                                  -records[i][field]["mean_log_sq"]))
    return records[order[len(order) // 2]]


def paired_family_network(family, rows_doc, net_records, key):
    from ml.rochester_baseline_matched import _paired
    net = pick_network(net_records, key, "pass")
    net_tag = net["tag"]
    if key == "hist":
        net_rows = [{"region": reg, "ieta": r["ieta"], "ipt": r["ipt"],
                     "hist_fit": r["ratio"]}
                    for reg in HELDOUT
                    for r in load(ML / f"{net_tag}_closure" / "hist_validation.json")["regions"][reg]["rows"]]
    else:
        net_doc = load(ML / f"{net_tag}_soft_closure.json")
        net_rows = [{"region": r["region"], "ieta": r["ieta"], "ipt": r["ipt"],
                     "soft_fit": r["ratio_soft_fit"]}
                    for r in net_doc["rows"] if r["region"] in HELDOUT]
    by_seed = {int(s["seed"]): s["rows"] for s in rows_doc["seeds"]}
    per = []
    for fit in family["fits"]:
        seed = int(fit["seed"])
        rows = [{"region": r["region"], "ieta": r["ieta"], "ipt": r["ipt"],
                 key + "_fit": r[key + "_fit"]}
                for r in by_seed.get(seed, []) if r.get(key + "_fit") is not None]
        if not rows:
            continue
        p = _paired(rows, net_rows, key + "_fit")
        p["seed"] = seed
        per.append(p)
    return {
        "estimator": key,
        "network_representative": {"tag": net_tag,
                                   "pass": net["heldout_" + key]["pass"]},
        "per_seed": per,
        "median_delta_pass": float(np.median([p["delta_pass_fraction_family_minus_network"]["median"] for p in per])) if per else None,
        "median_delta_log_sq": float(np.median([p["delta_mean_log_sq_family_minus_network"]["median"] for p in per])) if per else None,
        "mcnemar_p_median": float(np.median([p["mcnemar_p"] for p in per])) if per else None,
    }


def fixed_total(family, fisher_base):
    a0 = float(np.median([f["params"]["a0"] for f in family["fits"]]))
    sc = float(load(ML / "fisher_common_mode.json")["fixed_total"]["sigma_c_max"])
    lo = float(np.sqrt(max(a0 * a0 - 2.0 * sc * sc, 0.0)))
    return {"a0_GeV": a0, "a0_pct": 100 * a0, "sigma_c_max": sc,
            "sigma_c_max_pct": 100 * sc, "a0_lo_pct": 100 * lo, "a0_hi_pct": 100 * a0,
            "note": "median FSR family a0; delivered SC_MAX defines the upper edge"}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--nominal-family", default=str(ML / "fsr_family_round8_nominal.json"))
    ap.add_argument("--nominal-rows", default=str(ML / "fsr_family_round8_nominal_rows.json"))
    ap.add_argument("--variant-family", default=str(ML / "fsr_family_round8_variant.json"))
    ap.add_argument("--variant-rows", default=str(ML / "fsr_family_round8_variant_rows.json"))
    ap.add_argument("--network-tags", default="r8_fsr_s0,r8_fsr_s1,r8_fsr_s2")
    ap.add_argument("--fisher-nominal", default=str(ML / "fsr_fisher_round8_nominal.json"))
    ap.add_argument("--fisher-variant", default=str(ML / "fsr_fisher_round8_variant.json"))
    ap.add_argument("--out", default=str(ML / "fsr_consistent_round8.json"))
    ap.add_argument("--md", default=str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\docs\dimuon_anchor\docs") / "round8_fsr_consistent.md"))
    args = ap.parse_args()

    tags = [t.strip() for t in args.network_tags.split(",") if t.strip()]
    net = [network_seed(t) for t in tags]
    nom_doc = load(args.nominal_family)
    nom_rows = load(args.nominal_rows)
    nominal = family_summary(nom_doc, nom_rows)
    nominal["paired_vs_network"] = {
        "soft": paired_family_network(nom_doc, nom_rows, net, "soft"),
        "hist": paired_family_network(nom_doc, nom_rows, net, "hist"),
    }
    variant = None
    if Path(args.variant_family).exists():
        var_doc = load(args.variant_family)
        var_rows = load(args.variant_rows) if Path(args.variant_rows).exists() else {"seeds": []}
        variant = family_summary(var_doc, var_rows)
        if var_rows.get("seeds"):
            variant["paired_vs_network"] = {
                "soft": paired_family_network(var_doc, var_rows, net, "soft"),
                "hist": paired_family_network(var_doc, var_rows, net, "hist"),
            }
    record = {
        "note": "FSR dressing is applied to simulated truth only; every new flag defaults off.",
        "delivered_comparison": {"loss_per_cell": DELIVERED_LOSS,
                                 "closure_hist_pass": "21/36",
                                 "table1_family_soft": "16/20",
                                 "table1_family_hist": "14/20",
                                 "table1_network_soft": "15/20",
                                 "table1_network_hist": "11/20"},
        "kernel_nominal": {"path": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fsr_kernel_round8_nominal.json",
                           "sha256": sha256(ML / "fsr_kernel_round8_nominal.json")},
        "kernel_variant": {"path": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fsr_kernel_round8_variant.json",
                           "sha256": sha256(ML / "fsr_kernel_round8_variant.json")},
        "network": net,
        "network_pass_median": float(np.median([r["closure"]["n_pass"] for r in net])),
        "nominal": nominal,
        "variant": variant,
        "fisher_nominal": load(args.fisher_nominal),
        "fisher_variant": load(args.fisher_variant) if Path(args.fisher_variant).exists() else None,
        "fixed_total_nominal": fixed_total(nom_doc, None),
    }
    if variant:
        record["fixed_total_variant"] = fixed_total(var_doc, None)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=1), encoding="utf-8")

    lines = ["# Round 8 FSR self-consistency", "",
             "| arm | hist closure | held-out hist | held-out soft | median loss |",
             "|---|---:|---:|---:|---:|"]
    for r in net:
        lines.append(f"| network {r['tag']} | {r['closure']['n_pass']}/36 | "
                     f"{r['heldout_hist']['pass']}/20 | {r['heldout_soft']['pass']}/20 | "
                     f"{r['final_loss']:.5f} |")
    if nominal.get("table1"):
        t = nominal["table1"]
        lines.append(f"| family nominal | 36-slice eval not run | "
                     f"{t['hist']['pass']}/20 | {t['soft']['pass']}/20 | "
                     f"train loss {np.median([f['loss_per_cell'] for f in nominal['fits']]):.5f} |")
    lines += ["", "Network pass median: " + str(record["network_pass_median"]) + "/36", ""]
    md = Path(args.md)
    md.parent.mkdir(parents=True, exist_ok=True)
    md.write_text("\n".join(lines), encoding="utf-8")
    print("wrote", out)
    print("network pass", [r["closure"]["n_pass"] for r in net])
    print("network heldout hist", [r["heldout_hist"]["pass"] for r in net])
    print("network heldout soft", [r["heldout_soft"]["pass"] for r in net])
    print("family nominal heldout", nominal["table1"]["soft"]["pass"], nominal["table1"]["hist"]["pass"])
    if variant:
        print("family variant heldout", variant["table1"]["soft"]["pass"], variant["table1"]["hist"]["pass"])
    print("fixed_total", record["fixed_total_nominal"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
