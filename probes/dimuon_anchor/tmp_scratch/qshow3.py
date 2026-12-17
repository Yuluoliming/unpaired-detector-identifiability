# -*- coding: utf-8 -*-
import json,yaml
y=yaml.safe_load(open("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml",encoding="utf-8"))
q=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/probes/dimuon_anchor/tmp_scratch/n8_q.json",encoding="utf-8"))
keys=set(y["quantities"])|set(q)
for k in ["tail_common_mode","seed_spread","seed1_pass","seed2_pass","truth_prior_pass","closure_delivered_pass","closure_median_rel_unc","closure_seed_rel_unc"]:
    print(k, k in keys, json.dumps(y["quantities"].get(k) or q.get(k),ensure_ascii=False)[:180])
