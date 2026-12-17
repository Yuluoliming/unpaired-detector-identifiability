import sys
from pathlib import Path
import numpy as np, torch
REPO=Path(".").resolve()
for d in ("scripts","scripts_joint","scripts_sota","C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_joint/upsilon","C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts/paired"):
    sys.path.insert(0,str(REPO/d))
import structured_width_ladder as ladder
from joint_model import structured_scale_parameters
device=torch.device("cpu")
model,ck,cfg=ladder.load_frozen_model("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_J_structscale/best_model.pt",device); model.eval()
res=ladder.resolve_joint_config(cfg)
arrays,_,_,_=ladder.load_joint_regions(res,num_samples=None,use_cache=True,log=lambda m:None)
class A: z_source="filtered"; events=2000; seed=20261001
ens,_=ladder.load_z_ensemble(A(),res,arrays)
with torch.no_grad(): next(iter(structured_scale_parameters(model).values())).data.fill_(1.0)
for region in ("jpsi","z"):
    m,sig=ladder.decode_with_sigma(model,ens[region],draws=32,batch_size=16384,device=device,seed=20261001)
    per=m.std(axis=1,ddof=0)
    print(region, "n", m.shape[0], "mean per-event std %.3f" % (per.mean()),
          "median %.3f" % np.median(per), "q90 %.3f" % np.quantile(per,0.9), "q99 %.3f" % np.quantile(per,0.99),
          "max %.3f" % per.max(), "frac>2*median %.3f" % np.mean(per>2*np.median(per)))
    rng=np.random.default_rng(0)
    boot=[np.mean(rng.choice(per,300,replace=False)) for _ in range(200)]
    print("   bootstrap mean of 300-event sample: mean %.3f  spread(std) %.3f  rel %.1f%%" % (np.mean(boot), np.std(boot), 100*np.std(boot)/np.mean(boot)))
    # also: what does a 300-event random subset give for mean sqrt variance?
    print("   mean sqrt(var) over draws:", float(np.sqrt(m.var(axis=1,ddof=0)).mean()))
