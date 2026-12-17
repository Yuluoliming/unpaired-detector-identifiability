import json
from pathlib import Path
d = json.loads(Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/bench_information/task_headroom/results.json").read_text())
for sample, b in d["samples"].items():
    print(sample, "posterior calibration:", b["posterior"]["calibration_mean"])
    for seed, rec in b["per_seed"].items():
        cal = rec["posterior"].get("calibration")
        if cal:
            print("  seed", seed, "pull_std", cal["pull_std"], "cov68", cal["coverage68"], "training epochs", rec["posterior_training"]["epochs_run"], "best", rec["posterior_training"]["best_epoch"])
