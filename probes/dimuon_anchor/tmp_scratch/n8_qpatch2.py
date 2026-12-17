# -*- coding: utf-8 -*-
import json
p="C:/Users/AhrixMarin/Desktop/otus_program/probes/dimuon_anchor/tmp_scratch/n8_q.json"; q=json.load(open(p,encoding="utf-8"))
q["one_mev_binning"]={"category":"structural","description":"one MeV histogram binning; estimator definition, not a measurement"}
q["fwhm_sigma_constant"]={"category":"structural","description":"2.355 FWHM-to-sigma conversion constant; definition, not a measurement"}
q["seven_arms"]={"category":"structural","description":"seven nuisance arms; protocol count, not a measurement"}
q["two_width_definitions"]={"category":"structural","description":"two width definitions; protocol definition, not a measurement"}
json.dump(q,open(p,"w",encoding="utf-8"),ensure_ascii=False,indent=1)
print(len(q))
