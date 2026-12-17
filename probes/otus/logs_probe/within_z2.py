import json
from pathlib import Path
rows = {}
for name, path in (("Run_H_kneeAmp", "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/bench_information/run_j_readout/scorecard_kneeAmp/scorecard.json"),
                   ("Run_J_structscale", "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/bench_information/run_j_readout/scorecard/scorecard.json")):
    d = json.loads(Path(path).read_text())
    for region in ("jpsi","z"):
        blk = d["checkpoints"]["best_model"]["R"][region]
        rows[(name,region)] = (
            blk.get("within_robust_median_gev"), blk.get("required_robust_gev"),
            blk.get("within_robust_over_required"), blk.get("within_std_over_required"),
            blk.get("zero_noise_robust_gev"))
for k, v in rows.items():
    print(k, "within_robust=%.4f req=%.4f robust/req=%.3f std/req=%.3f zero_noise_robust=%.4f" % v)
