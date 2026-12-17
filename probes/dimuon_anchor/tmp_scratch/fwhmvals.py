# -*- coding: utf-8 -*-
import json
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fwhm_systematics.json",encoding="utf-8"))["models"]
for k,v in d.items():
    print(k, v.get("fwhm_data_MeV"), v.get("fwhm_sim_MeV"), v.get("fwhm_ratio"), v.get("gauss_fwhm_data_MeV"), v.get("gauss_fwhm_sim_MeV"), v.get("gauss_fwhm_ratio"))
