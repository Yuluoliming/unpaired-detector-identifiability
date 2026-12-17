import json
from pathlib import Path
cfg = json.loads(Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_A_inDomainCalib/config.resolved.json").read_text(encoding="utf-8"))
spec = cfg["model"]["decoder_noise_overrides"]["core_sigma_floor_spec"]
print("A config spec keys:", list(spec.keys()))
for k in ("scale","eta_bins","knee_pt_gev","tail_ratio","sigma_cap","pt_max_gev","linear_offset","linear_slope"):
    print(k, ":", spec.get(k))
print("\nz region prior selection:", cfg["regions"]["z"].get("theory_prior_selection"))
print("jpsi prior selection:", cfg["regions"]["jpsi"].get("theory_prior_selection"))
print("muon selection z:", cfg["regions"]["z"].get("muon_selection"))
