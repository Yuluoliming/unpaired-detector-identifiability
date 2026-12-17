import json, math
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
ARMS = {
 "v26": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v26_meanlim/hist_validation.json",
 "common-frozen": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v30_common/hist_validation.json",
 "common-ft-1e-3": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v30_common_ft/hist_validation.json",
 "common-ft-1e-4": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v30_common_ft_lr1e4/hist_validation.json",
 "control-ft-1e-4": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v30_control_ft_lr1e4/hist_validation.json",
}
for k,p in ARMS.items():
 j=json.loads((ROOT/p).read_text()); rows={}
 for reg in ("jpsi","psi2s","ups1s"):
  for r in j["regions"].get(reg,{}).get("rows",[]): rows[(reg,r["ieta"],r["ipt"])]=r
 print("\n"+k, j.get("overall_primary"))
 for reg in ("jpsi","psi2s","ups1s"):
  rr=[v for (a,i,p),v in rows.items() if a==reg]
  if rr:
   lr=sorted(abs(math.log(v["ratio"])) for v in rr)
   print(f" {reg:6s} pass={sum(abs(v['ratio']-1)<=.1 for v in rr)}/{len(rr)} "
         f"median={sorted(v['ratio'] for v in rr)[len(rr)//2]:.3f} med|log|={lr[len(lr)//2]:.3f}")
