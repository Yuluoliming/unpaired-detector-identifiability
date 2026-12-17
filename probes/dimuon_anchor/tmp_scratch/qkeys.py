# -*- coding: utf-8 -*-
import json,yaml
y=yaml.safe_load(open("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml",encoding="utf-8"))
q=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/probes/dimuon_anchor/tmp_scratch/n8_q.json",encoding="utf-8"))
keys=set(y["quantities"])|set(q)
for pat in ["tail","seed40","train_cell","highpt","mass_window","seed_spread","truth_ensemble","reference_fluctuation","n_cells_19","two_sigma","power","six_seed","n_seeds"]:
    print(pat, sorted(k for k in keys if pat in k))
