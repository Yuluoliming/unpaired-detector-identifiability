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
ens,_=ladder.load_z_ensemble(type("A",(),{"z_source":"filtered","events":1000,"seed":20261001})(),res,arrays)
param=next(iter(structured_scale_parameters(model).values()))
# A: set parameter
for s in (1.0,0.85):
    with torch.no_grad(): param.data.fill_(s)
    m,_=ladder.decode_with_sigma(model,ens["jpsi"],draws=24,batch_size=16384,device=device,seed=20261001)
    st=ladder.within_z_stats(m)
    print(f"param s={s}: jpsi std_mean {st['within_std_mean_gev']*1e3:.3f} var_mean {st['within_variance_mean_gev2']**0.5*1e3:.3f}")
# B: factor via patch
with torch.no_grad(): param.data.fill_(1.0)
for s in (1.0,0.85):
    f=scan.factor_fn_uniform(s)
    meas=scan.measure_family(model,ens,ladder.UPSILON_PRIOR_DEFAULT,device,f,events=1000,draws=24,upsilon_events=5000,seed=20261001)
    print(f"patch s={s}: jpsi std {meas['jpsi']['within_std_gev']*1e3:.3f}")
