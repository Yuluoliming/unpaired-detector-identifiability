
import json, pathlib
j = json.loads((pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7a/J6_ttbar_dphi.json")).read_text(encoding="utf-8"))
d = j["section_5_dR_composition"]["caliber_B_tight_x_abs_dxy"]
print("top keys:", list(d.keys()))
tt = [r for r in d["ttbar"] if r.get("tight")=="dR_lt_0.01"]
rf = [r for r in d["reference"] if r.get("tight")=="dR_lt_0.01"]
for a,b in zip(tt, rf):
    s_tt = a["dphi"]["sigma68"]; s_rf = b["dphi"]["sigma68"]
    print(a["label"], "n_tt", a["n"], "n_ref", b["n"], "sigma68", s_tt, s_rf, "ratio", (s_tt/s_rf) if s_rf else None)
