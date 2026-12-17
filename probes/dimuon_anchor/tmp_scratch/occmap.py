# -*- coding: utf-8 -*-
import yaml
y=yaml.safe_load(open("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml",encoding="utf-8"))
for o in y["occurrences"]:
    if o["quantity"] in ("closure_hist_pass","tail_pass_008","closure_median_rel_unc","n_highpt_cells"):
        print(o["quantity"],o["text"],repr(o["anchor"][:70]))
