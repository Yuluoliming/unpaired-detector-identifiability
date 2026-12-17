import json
from pathlib import Path

def walk(node, path, out):
    if isinstance(node, dict):
        for k, v in node.items():
            walk(v, f"{path}.{k}" if path else str(k), out)
    elif isinstance(node, list):
        for i, v in enumerate(node): walk(v, f"{path}[{i}]", out)
    elif isinstance(node, (int, float)) and not isinstance(node, bool):
        out.append((path, float(node)))

def dump(title, rel, keep, limit=14):
    p = Path(rel); print(f"\n=== {title}  [{rel}]")
    if not p.exists(): print("  (missing)"); return
    data = json.loads(p.read_text(encoding="utf-8"))
    out = []; walk(data, "", out)
    if isinstance(data, dict):
        for k in ("selection", "status", "selected"):
            if k in data: print(f"  {k}: {json.dumps(data[k])[:220]}")
    n = 0
    for path, value in out:
        if not all(k in path for k in keep): continue
        print(f"  {path} = {value:.6g}"); n += 1
        if n >= limit: print("  ..."); break

dump("scorecard gates R (kneeKernel)", "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/scorecard/Run_H_kneeKernel/scorecard.json",
     keep=("gates", "R."), limit=16)
dump("scorecard gates C (kneeKernel)", "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/scorecard/Run_H_kneeKernel/scorecard.json",
     keep=("gates", "C."), limit=16)
dump("Upsilon medians (kneeKernel)", "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_H_kneeKernel/upsilon_peak_medians_native/upsilon_peak_medians.json",
     keep=("minus_cms",), limit=14)
dump("ppzee error decomposition", "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/ppzee/error_decomposition/error_decomposition.json",
     keep=("residual",), limit=8)
dump("ppzee quantile calibration", "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/ppzee/quantile_calibration/quantile_calibration.json",
     keep=("coverage",), limit=8)
dump("I2 joint calibration", "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/kernel_joint_calibration/joint_calibration.json",
     keep=("ratio_robust",), limit=12)
dump("I6 Upsilon map spread", "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/upsilon_map_spread/upsilon_map_spread.json",
     keep=("residual_std",), limit=12)
