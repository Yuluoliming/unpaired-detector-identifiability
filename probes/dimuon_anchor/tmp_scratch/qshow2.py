# -*- coding: utf-8 -*-
import json,yaml
y=yaml.safe_load(open("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml",encoding="utf-8"))
q=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/probes/dimuon_anchor/tmp_scratch/n8_q.json",encoding="utf-8"))
for k in ["tail_002","ftail","tail_pass_002","tail_pass_004","tail_pass_008","n_highpt_cells","highpt_cells","two_truth_ensembles","truth_ensemble_pass_shift"]:
    v=y["quantities"].get(k) or q.get(k)
    print(k,json.dumps(v,ensure_ascii=False))
