import json
from pathlib import Path

def ratios(path):
    d = json.loads(Path(path).read_text())
    out = {}
    for label in ("best_model",):
        ck = d["checkpoints"][label]
        R = ck.get("R", {})
        for region in ("jpsi", "z"):
            blk = R.get(region)
            if not blk: continue
            out[region] = {
                "within_std_mean_gev": blk.get("within_std_mean_gev"),
                "required_std_gev": blk.get("required_std_gev"),
                "ratio_std": blk.get("within_std_mean_gev", 0)/blk.get("required_std_gev", 1),
                "ratio_robust": blk.get("within_robust_median_gev", 0)/blk.get("required_robust_gev", 1),
                "within_robust_median_gev": blk.get("within_robust_median_gev"),
                "required_robust_gev": blk.get("required_robust_gev"),
            }
    return out

for name, path in (
    ("Run_H_kneeAmp (frozen 1.10 reference)", "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/bench_information/run_j_readout/scorecard_kneeAmp/scorecard.json"),
    ("Run_J_structscale (marginal, s=0.926)", "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/bench_information/run_j_readout/scorecard/scorecard.json"),
):
    print("="*20, name)
    for region, v in ratios(path).items():
        print(f"  {region}: within_std {v['within_std_mean_gev']*1e3:.2f} MeV / req {v['required_std_gev']*1e3:.2f} = {v['ratio_std']:.3f}; robust ratio {v['ratio_robust']:.3f}")
