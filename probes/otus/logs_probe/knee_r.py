import json
from pathlib import Path
for name, path in (("kneeAmp", "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/bench_information/run_j_readout/scorecard_kneeAmp/scorecard.json"),
                   ("structscale", "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/bench_information/run_j_readout/scorecard/scorecard.json")):
    d = json.loads(Path(path).read_text())
    blk = d["checkpoints"]["best_model"]["R"]["jpsi"]
    print("="*15, name, "R/jpsi keys:", list(blk.keys()))
    for k in ("within_std_mean_gev","required_std_gev","within_robust_median_gev","required_robust_gev","status","native_ensemble_std_gev","conditional_mean_std_gev"):
        print("  ", k, "=", blk.get(k))
