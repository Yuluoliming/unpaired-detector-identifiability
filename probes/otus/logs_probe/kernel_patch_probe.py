import sys, json
from pathlib import Path
import torch
REPO = Path(".").resolve()
for d in ("scripts","scripts_joint","scripts_sota","C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_joint/upsilon","C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts/paired"):
    sys.path.insert(0, str(REPO/d))
import structured_width_ladder as ladder
model, ck, cfg = ladder.load_frozen_model("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_A_inDomainCalib/best_model.pt", torch.device("cpu"))
print("model attrs:", [a for a in dir(model) if not a.startswith("_")][:20])
dec = model.decoder
print("decoder type:", type(dec).__name__, "steps:", len(dec.steps))
step = dec.steps[0]
spec = step.sigma_floor_spec
print("spec type:", type(spec), "keys:", list(spec.keys()))
print("mode:", spec.get("mode"), "scale:", spec.get("scale"))
print("offset:", spec["linear_offset"])
print("slope:", spec["linear_slope"])
print("freeze:", step.freeze_noise_amplitude, "df:", step.student_t_df, "tail multipliers:", step.core_noise_multiplier, step.tail_noise_multiplier)
print("head:", type(step.head).__name__)
