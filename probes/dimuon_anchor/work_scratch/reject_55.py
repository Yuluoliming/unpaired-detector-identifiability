import json, pathlib
import numpy as np
d = json.loads(pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/angle_residual.json").read_text(encoding="utf-8"))
print("=== why the practical version fails ===")
print(f"  residual width                   : {d['median_analytic_residual_mrad']:.1f} mrad")
print(f"  sigma_phi = 1e-4 moves it by     : 0.0088 mrad  (from the Jacobian)")
rel = 0.0088/d["median_analytic_residual_mrad"]
print(f"  relative sensitivity per s_phi   : {rel:.2e}")
print(f"  assumed per-cell precision       : 1e-2")
print(f"  sensitivity / precision          : {rel/1e-2:.2e}   -> {1e-2/rel:.0f}x below detectability")
print()
print("  the natural decay-orientation spread at fixed (m,pT,y) is ~55 mrad;")
print("  the smearing moves the width by 0.009 mrad. A per-event residual cannot")
print("  separate them, no matter how the median is estimated.")
out={**d,
 "why_practical_fails":{
  "residual_width_mrad": d["median_analytic_residual_mrad"],
  "width_change_per_unit_s_phi_mrad": 0.0088,
  "relative_sensitivity": rel,
  "assumed_precision": 0.01,
  "deficit_factor": 1e-2/rel,
  "explanation":("the opening angle at fixed (m,pT,y) varies by ~55 mrad with the decay "
                 "orientation, while sigma_phi moves its width by 0.009 mrad. A per-event "
                 "residual against any estimate of the expected angle removes the mean but "
                 "not that spread, so the smearing is 6000x below the measurable precision "
                 "of the width.")},
 "the_5p5_is_now_rejected":("the earlier 5.5x came from subtracting the PER-EVENT truth, "
   "which removes the decay-orientation spread entirely -- an amount of information the "
   "data cannot supply. Two practical constructions (raw width, analytic-median residual) "
   "give 1.0x and 1.1x, so the constructive answer is withdrawn."),
 "what_it_would_actually_take":("not a reconstructed-pair observable at all. Either a "
   "per-event truth, or an observable at the sub-detector level (track segments, hits) "
   "where the angular deflection is measured before the pair is formed."),
 "bracket": {**d.get("bracket", {}), "analytic_residual_measured": d["improvement"]}}
pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/angle_residual.json").write_text(json.dumps(out,indent=1),encoding="utf-8")
print("\nupdated results/ml/angle_residual.json with the rejection")
