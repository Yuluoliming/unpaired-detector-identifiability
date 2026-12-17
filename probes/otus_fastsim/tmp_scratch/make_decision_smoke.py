
import json, pathlib
root = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/probes/otus_fastsim/t7b_decision_smoke")
root.mkdir(parents=True, exist_ok=True)

def ev(model, split, kind, record, c1f3, c1f5, c2pass, c3, c4med, c4max, n_params=1000, c6=None, name=None):
    obj = {
        "schema": "g2_eval/v1",
        "task": "T7b g2_eval (PREREG_G2 v1.1 sections 2/4.1/4.2/5/6)",
        "subcommand": "eval",
        "model": {"name": model, "metadata": {"n_params": n_params}},
        "dataset": {"name": name or ("val" if split == "val" else "sim1235x_muons_full_v1"), "kind": kind, "record": record, "split": split, "n_rows_after_split": 1000},
        "evaluations": {"Bprime": {"cut": "Bprime", "n_a": 500, "n_b": 500, "evaluation": {
            "C1": {"summary": {"n_cells": 40, "n_cells_exceed_f3": c1f3, "n_cells_exceed_f5": c1f5}},
            "C2": {"summary": {"n_groups": 8, "n_groups_pass": c2pass}},
            "C3": {"summary": {"n_cells": 40, "n_cells_exceed": c3}},
            "C4": {"summary": {"z_median": c4med, "z_max": c4max, "z_max_abs": c4max}},
        }}},
        "C6": c6,
    }
    return obj

files = {}
files["b0_val"] = ev("B0", "val", "single_process", None, 24, 17, 0, 1, 0.69, 9.85, 1740, {"cpu_mu_per_s": 6.7e6, "gpu_mu_per_s": 2.9e8})
files["b0phi_val"] = ev("B0phi", "val", "single_process", None, 24, 17, 3, 0, 0.74, 9.70, 2320, {"cpu_mu_per_s": 5.7e6, "gpu_mu_per_s": 1.9e8})
files["b0e_val"] = ev("B0e", "val", "single_process", None, 2, 1, 0, 0, -0.36, 8.02, 870870, {"cpu_mu_per_s": 3.8e6, "gpu_mu_per_s": 1.9e8})
files["b5_val"] = ev("B5", "val", "single_process", None, 2, 1, 0, 0, -0.36, 8.02, 34563, {"cpu_mu_per_s": 1.2e6, "gpu_mu_per_s": 2.8e7})
for model, f3, f5, c2, c3, c4 in (("B0", 21, 18, 0, 1, 1.05), ("B0phi", 21, 18, 3, 1, 1.03), ("B0e", 0, 0, 0, 1, -0.05), ("B5", 0, 0, 0, 1, -0.05)):
    for rec in ("12355", "12356", "12357"):
        files[f"{model}_{rec}"] = ev(model, "crossproc", "crossproc", rec, f3, f5, c2, c3, c4, 5.0, 1000)
for key, obj in files.items():
    (root / f"{key}.json").write_text(json.dumps(obj), encoding="utf-8")
speed = {"models": {k: {"cpu_mu_per_s": v, "gpu_mu_per_s": 1e7} for k, v in (("N1", 5e5), ("F1", 8e5))}}
(root / "speed.json").write_text(json.dumps(speed), encoding="utf-8")
hard = json.loads((root / "b0e_val.json").read_text())
hard["model"]["name"] = "N1"
hard["model"]["metadata"]["n_params"] = 172308
hard["dataset"]["split"] = "val"
hard["evaluations"]["Bprime"]["evaluation"]["C1"]["summary"] = {"n_cells": 40, "n_cells_exceed_f3": 1, "n_cells_exceed_f5": 1}
(root / "n1_val.json").write_text(json.dumps(hard), encoding="utf-8")
hard2 = json.loads((root / "b0_val.json").read_text())
hard2["model"]["name"] = "N1"
hard2["evaluations"]["Bprime"]["evaluation"]["C1"]["summary"] = {"n_cells": 40, "n_cells_exceed_f3": 1, "n_cells_exceed_f5": 1}
hard2["dataset"]["split"] = "crossproc"
hard2["dataset"]["record"] = "12355"
(root / "n1_12355.json").write_text(json.dumps(hard2), encoding="utf-8")
(root / "family.json").write_text(json.dumps({"cnf": ["N1"], "cfm": []}), encoding="utf-8")
print("wrote", len(files) + 4, "files")
