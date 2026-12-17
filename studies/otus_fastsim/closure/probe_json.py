import json,glob,os
for f in ["C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a/U6_e_z_nominal_nominal_nominal.json","C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a/U6_e_ups1s_nominal_nominal_nominal.json"]:
    d=json.load(open(f))
    print(f, sorted(k for k in d.keys()))
    print("  fsr_applied_per_copy", d.get("fsr_applied_per_copy"), "redraw", d.get("fsr_redraw_per_copy"), "n_sel", d.get("n_selected_pairs"), "n_entries", d.get("n_entries"), "sumw", round(d.get("sum_weight",0),1))
