import json
from pathlib import Path
d = json.loads(Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/bench_information/run_j_readout/scorecard_kneeAmp/scorecard.json").read_text())
for region in ("jpsi","z"):
    b = d["checkpoints"]["best_model"]["R"][region]
    print(region, {k: b.get(k) for k in ("required_std_gev","required_robust_gev","within_std_rms_gev","within_robust_median_gev","within_std_over_required","within_robust_over_required","sigma_noise_only_gev","reference_source","prior_path_used")})
