import json
from pathlib import Path
runs = {
 "Run_H_kneeAmp (frozen 1.10)": "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/bench_information/run_j_readout/scorecard_kneeAmp/scorecard.json",
 "Run_J_structscale (marginal only)": "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/bench_information/run_j_readout/scorecard/scorecard.json",
 "Run_J_structscale_anchor (anchor w=20)": "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/bench_information/run_j_readout/scorecard_anchor/scorecard.json",
}
readouts = {
 "Run_H_kneeAmp (frozen 1.10)": None,
 "Run_J_structscale (marginal only)": "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/bench_information/run_j_readout/readout_Run_J_structscale.json",
 "Run_J_structscale_anchor (anchor w=20)": "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/bench_information/run_j_readout/readout_Run_J_structscale_anchor.json",
}
print(f"{'run':44s}{'1S/CMS':>8}{'jpsi_wz':>9}{'z_wz':>8}")
for name, path in runs.items():
    d = json.loads(Path(path).read_text())
    R = d["checkpoints"]["best_model"]["R"]
    j = R["jpsi"]["within_robust_over_required"]; z = R["z"]["within_robust_over_required"]
    peak = ""
    rp = readouts.get(name)
    if rp:
        r = json.loads(Path(rp).read_text())
        # find continuumReweighted ratio
        runs_block = r.get("runs") or r
        def find_ratio(o):
            if isinstance(o, dict):
                for k,v in o.items():
                    if k == "signal_sigma_over_cms_mev" and isinstance(v,(int,float)): return v
                    res = find_ratio(v)
                    if res is not None: return res
            elif isinstance(o, list):
                for v in o:
                    res = find_ratio(v)
                    if res is not None: return res
            return None
        peak = find_ratio(r)
        peak = f"{peak:.3f}" if peak is not None else "-"
    else:
        peak = "0.995-1.007*"
    print(f"{name:44s}{peak:>8}{j:9.3f}{z:8.3f}")
print("\n* recorded range for the frozen reference (memory 1.43)")
