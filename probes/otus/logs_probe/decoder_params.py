import sys
from pathlib import Path
import torch
REPO=Path(".").resolve()
for d in ("scripts","scripts_joint","scripts_sota","C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_joint/upsilon"):
    sys.path.insert(0,str(REPO/d))
from decode_prior import load_frozen_model
model,_ck,cfg=load_frozen_model("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_J_structscale/best_model.pt", torch.device("cpu"))
print("model class:", type(model).__name__, "| decoder steps:", len(model.decoder.steps), "| encoder steps:", len(model.encoder.steps))
tot=sum(p.numel() for p in model.parameters())
print("total params:", tot)
for part in ("encoder","decoder"):
    mod=getattr(model,part)
    n=sum(p.numel() for p in mod.parameters())
    grad=sum(p.numel() for p in mod.parameters() if p.requires_grad)
    print(f"{part}: params {n}, requires_grad {grad}")
    for i,step in enumerate(mod.steps):
        mlp=sum(p.numel() for p in step.mlp.parameters())
        mlp_grad=sum(p.numel() for p in step.mlp.parameters() if p.requires_grad)
        head=sum(p.numel() for p in step.head.parameters())
        head_grad=sum(p.numel() for p in step.head.parameters() if p.requires_grad)
        print(f"  step{i}: mlp {mlp} (grad {mlp_grad}), head {head} (grad {head_grad}), noise_mode={getattr(step,'noise_amplitude_mode',None)}, mean_stripped={getattr(step.head,'_mean_rows_stripped',None)}")
print("structured scale params:", [(k, tuple(v.shape), v.requires_grad) for k,v in (lambda m: {f"decoder_step{i}_{j}": p for i,st in enumerate(m.decoder.steps) for j,p in enumerate([getattr(st,'amplitude_scale_parameter',None)] if getattr(st,'amplitude_scale_parameter',None) is not None else [])})(model).items()])
