import sys
from pathlib import Path
import numpy as np, torch
REPO=Path(".").resolve()
for d in ("scripts","scripts_joint","scripts_sota","C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_joint/upsilon","C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts/paired"):
    sys.path.insert(0,str(REPO/d))
import structured_width_ladder as ladder
import structured_shape_scan as scan
from joint_model import structured_scale_parameters
device=torch.device("cpu")
model,ck,cfg=ladder.load_frozen_model("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_J_structscale/best_model.pt",device); model.eval()
res=ladder.resolve_joint_config(cfg)
arrays,_,_,_=ladder.load_joint_regions(res,num_samples=None,use_cache=True,log=lambda m:None)
class A: z_source="filtered"; events=300; seed=20261001
ens,_=ladder.load_z_ensemble(A(),res,arrays)
with torch.no_grad(): next(iter(structured_scale_parameters(model).values())).data.fill_(1.0)
for s in (1.0,0.85):
    for (ev,dr) in ((300,8),(500,16),(1000,24)):
        m=scan.measure_family(model,ens,ladder.UPSILON_PRIOR_DEFAULT,device,scan.factor_fn_uniform(s),events=ev,draws=dr,upsilon_events=5000,seed=20261001)
        print(f"s={s} ev={ev} draws={dr}: jpsi std {m['jpsi']['within_std_gev']*1e3:.3f} sqrtvar {m['jpsi']['within_variance_gev2']**0.5*1e3:.3f} z {m['z']['within_std_gev']*1e3:.1f}")
