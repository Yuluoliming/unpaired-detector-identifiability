import json
from pathlib import Path
runs = {
 "Run_H_kneeAmp (frozen 1.10, reference)": ("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/bench_information/run_j_readout/scorecard_kneeAmp/scorecard.json", None, "0.995-1.007"),
 "Run_J_structscale (marginal, s=0.926)": ("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/bench_information/run_j_readout/scorecard/scorecard.json", "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/bench_information/run_j_readout/readout_Run_J_structscale.json", None),
 "Run_J_structscale_anchor (anchor w=20, s=1.0585)": ("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/bench_information/run_j_readout/scorecard_anchor/scorecard.json", "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/bench_information/run_j_readout/readout_Run_J_structscale_anchor.json", None),
 "Run_J_structscale_paired (surrogate, s=0.9985)": ("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/bench_information/run_j_readout/scorecard_paired/scorecard.json", "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/bench_information/run_j_readout/readout_Run_J_structscale_paired.json", None),
}
def find_ratio(o):
    if isinstance(o, dict):
        for k,v in o.items():
            if k == "signal_sigma_over_cms_mev" and isinstance(v,(int,float)): return v
            r = find_ratio(v)
            if r is not None: return r
    elif isinstance(o, list):
        for v in o:
            r = find_ratio(v)
            if r is not None: return r
    return None
print(f"{'run':50s}{'1S/CMS':>10}{'jpsi_wz':>9}{'z_wz':>8}")
for name, (sc, ro, fixed) in runs.items():
    d = json.loads(Path(sc).read_text())
    R = d["checkpoints"]["best_model"]["R"]
    j = R["jpsi"]["within_robust_over_required"]; z = R["z"]["within_robust_over_required"]
    peak = fixed if fixed else f"{find_ratio(json.loads(Path(ro).read_text())):.3f}"
    print(f"{name:50s}{peak:>10}{j:9.3f}{z:8.3f}")
