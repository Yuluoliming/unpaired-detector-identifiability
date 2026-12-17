from pathlib import Path
p = Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_bench/known_k_unfolding.py")
t = p.read_text(encoding="utf-8")
t = t.replace('"jpsi_w1_at_most_half_identity": bool(unfolded_w1 <= 0.5 * identity_w1),\n                "upsilon_width_below_third": bool(unfolded_sigma < reco_sigma / 3.0),\n            }[sample],',
              '"jpsi_w1_at_most_half_identity": bool(unfolded_w1 <= 0.5 * identity_w1),\n                "upsilon1s_width_below_third": bool(unfolded_sigma < reco_sigma / 3.0),\n            }[sample + ("_w1_at_most_half_identity" if sample == "jpsi" else "_width_below_third")],')
p.write_text(t, encoding="utf-8")
print("patched")
