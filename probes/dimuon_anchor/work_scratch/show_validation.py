import json
from pathlib import Path

R = Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml")
d = json.loads((R / "simulator_validation.json").read_text(encoding="utf-8"))
print("checkpoint:", d["checkpoint"])
print(f"{'region':7s} {'sig_real':>9s} {'sig_sim':>9s} {'ratio':>7s} {'/sqrt2':>8s} {'KS':>7s}")
for k, v in d["regions"].items():
    print(f"{k:7s} {v['sigma_real_MeV']:9.1f} {v['sigma_sim_MeV']:9.1f} "
          f"{v['sigma_ratio']:7.3f} {v['ratio_over_sqrt2']:8.3f} {v['ks_shape']:7.4f}")
print("--- Test B ---")
for k, v in d["tests"]["double_application"].items():
    print(f"{k:7s} ratio={v['ratio']:.3f} implied_model/data={v['implied_model_sigma_over_data']:.3f}")
print("--- fit per-bin held-out (all3, core-width objective) ---")
f = json.loads((R / "fit_report_all3.json").read_text(encoding="utf-8"))
for r, h in f["held_out"].items():
    print(f"  {r:7s} mean_ratio={h['mean_ratio']:.3f} rms_log={h['rms_log_ratio']:.4f} bins={h['n_bins']}")
