# -*- coding: utf-8 -*-
import yaml,json
d=yaml.safe_load(open("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml",encoding="utf-8"))
for k in ["sigma_phi_over_a0","bg_jpsi_pct","gauge_ks_closed","gauge_ks_gap","core_gap_mev" if "core_gap_mev" in d["quantities"] else "scaling_median_about_fifty"]:
    print(k,json.dumps(d["quantities"][k],ensure_ascii=False,indent=1))
