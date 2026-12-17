import sys
from pathlib import Path
import torch
REPO=Path(".").resolve()
for d in ("scripts","scripts_joint","scripts_sota","C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_joint/upsilon"):
    sys.path.insert(0,str(REPO/d))
from decode_prior import load_frozen_model
model,_ck,cfg=load_frozen_model("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_J_structscale/best_model.pt", torch.device("cpu"))
print("total:", sum(p.numel() for p in model.parameters()))
print("\n-- named parameter groups --")
for name,_p in model.named_parameters():
    print(" ", name, tuple(_p.shape), "grad" if _p.requires_grad else "frozen")
print("\n-- decoder steps submodules --")
for i,step in enumerate(model.decoder.steps):
    kids=[(n,type(m).__name__,sum(p.numel() for p in m.parameters())) for n,m in step.named_children()]
    print(f"step{i}:", kids)
print("\n-- encoder steps submodules --")
for i,step in enumerate(model.encoder.steps):
    kids=[(n,type(m).__name__,sum(p.numel() for p in m.parameters())) for n,m in step.named_children()]
    print(f"step{i}:", kids)
print("\ndecoder mean_mode:", [getattr(s,"mean_mode",None) for s in model.decoder.steps], "noise_mode:", [getattr(s,"noise_amplitude_mode",None) for s in model.decoder.steps])
print("encoder mean_mode:", [getattr(s,"mean_mode",None) for s in model.encoder.steps], "noise_mode:", [getattr(s,"noise_amplitude_mode",None) for s in model.encoder.steps])
