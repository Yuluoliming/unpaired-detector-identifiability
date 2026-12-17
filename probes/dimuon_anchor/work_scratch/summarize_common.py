import json, math, torch, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
ARMS={
 "v26":"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v26_meanlim/hist_validation.json",
 "common-3d-frozen":"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v30_common/hist_validation.json",
 "common-3d-ft-1e-3":"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v30_common_ft/hist_validation.json",
 "common-3d-ft-1e-4":"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v30_common_ft_lr1e4/hist_validation.json",
 "common-1d-ft-1e-4":"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v31_common_a_lr1e4/hist_validation.json",
 "control-ft-1e-4":"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v30_control_ft_lr1e4/hist_validation.json",
}
out={"arms":{},"note":"same 36 slices; fixed 10% band; no paper edits"}
for k,p in ARMS.items():
 j=json.loads((ROOT/p).read_text()); rows={}
 for reg in ("jpsi","psi2s","ups1s"):
  for r in j["regions"].get(reg,{}).get("rows",[]): rows[(reg,r["ieta"],r["ipt"])]=r
 regs={}
 for reg in ("jpsi","psi2s","ups1s"):
  rr=[v for (a,i,pi),v in rows.items() if a==reg]
  regs[reg]={"n":len(rr),"pass":sum(abs(v["ratio"]-1)<=.10 for v in rr),
             "median_ratio":float(sorted(v["ratio"] for v in rr)[len(rr)//2]) if rr else None}
 out["arms"][k]={"overall":j.get("overall_primary"),"regions":regs}
 print(k,j.get("overall_primary"),regs)
# common amplitude on a fixed kinematic grid
sys.path.insert(0,'code')
from ml.neural_response import NeuralResponse
for tag in ["v30_common","v30_common_ft","v30_common_ft_lr1e4","v31_common_a_lr1e4"]:
 d=torch.load(ROOT/f"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/neural_response_{tag}.pt",map_location="cpu")
 sd=d["state_dict"]; cd=int(sd["common_max"].numel()) if "common_max" in sd else 0
 if cd==0: continue
 m=NeuralResponse(n_components=2,hidden=96,n_layers=3,sig_hi=tuple(sd["sig_hi"].tolist()),common_dim=cd,common_max=tuple(sd["common_max"].tolist()))
 m.load_state_dict(sd); m.eval(); g=torch.Generator().manual_seed(0); n=20000
 p1=torch.exp(torch.rand(n,generator=g)*3+torch.log(torch.tensor(5.0)))
 p2=torch.exp(torch.rand(n,generator=g)*3+torch.log(torch.tensor(5.0)))
 e1=(torch.rand(n,generator=g)*2-1)*2.4; e2=(torch.rand(n,generator=g)*2-1)*2.4
 q1=torch.where(torch.rand(n,generator=g)<.5,-1.,1.); q2=-q1
 c=m.sample_common(torch.log(p1),e1,q1,torch.log(p2),e2,q2,generator=g)
 out["arms"].setdefault(tag,{})["common"]={"dim":cd,"mean":c.mean(0).tolist(),"std":c.std(0).tolist(),"max":sd["common_max"].tolist()}
(ROOT/"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/common_mode_summary.json").write_text(json.dumps(out,indent=1))
print("wrote results/ml/common_mode_summary.json")
