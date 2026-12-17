# -*- coding: utf-8 -*-
import yaml
d=yaml.safe_load(open("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml",encoding="utf-8"))
for k in sorted(d["quantities"]):
    if "sigma_phi_injected" in k or "injection_closure" in k or "injection_rows" in k or "n_train_anchors" in k or "n_params_network" in k:
        print(k,d["quantities"][k])
