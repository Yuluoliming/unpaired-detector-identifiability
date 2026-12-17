# -*- coding: utf-8 -*-
import json
p="C:/Users/AhrixMarin/Desktop/otus_program/probes/dimuon_anchor/tmp_scratch/n8_q.json"
q=json.load(open(p,encoding="utf-8"))
q["fwhm_density_mixture"]["source"]["path"]=["results","train12","yield_events","density","free_mean"]
q["fwhm_density_mixture"]["description"]="density-normalised twelve-anchor mixture FWHM using free means, MeV"
q["fwhm_model_narrower_pct"]={"category":"derived","description":"how much narrower the raw model FWHM is than the raw data FWHM, percent","expr":"(1-q[\"fwhm_model\"]/q[\"fwhm_data_raw_69p9\"])*100"}
q["fwhm_excess_over_model"]={"category":"derived","description":"density mixture FWHM excess over the model FWHM, percent","expr":"(q[\"fwhm_density_mixture\"]/q[\"fwhm_model\"]-1)*100"}
q["two_numbers_structural"]={"category":"structural","description":"two closure numbers; expository count, not a measurement"}
q["ten_percent_band"]={"category":"structural","description":"ten percent pass band; protocol definition, not a measurement"}
q["one_slice_gated"]={"category":"structural","description":"one gated slice; count of a protocol selection, not a measurement"}
q["two_other_ups"]={"category":"structural","description":"two other Upsilon slices; expository count, not a measurement"}
q["two_width_estimators"]={"category":"structural","description":"two width estimators; protocol definition, not a measurement"}
q["minus_one_pass_definition"]={"category":"structural","description":"minus one in the absolute ratio pass definition; formula structure, not a measurement"}
q["three_orders"]={"category":"structural","description":"three orders of magnitude; order-of-magnitude statement, not a measured value"}
q["two_disjoint_draws"]={"category":"structural","description":"two disjoint draws; protocol count, not a measurement"}
q["one_is_no_better"]={"category":"structural","description":"gauge of one means no better than doing nothing; definition, not a measurement"}
q["three_gauges"]={"category":"structural","description":"three gauges; protocol count, not a measurement"}
q["three_core_windows"]={"category":"structural","description":"three core windows; protocol count, not a measurement"}
q["two_attempts"]={"category":"structural","description":"two attempts to score the full distribution; expository count, not a measurement"}
q["threshold_min_count"]={"category":"input","description":"minimum simulated pairs per cell in the shape loss","source":{"kind":"text","file":"C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/fit_shape_loss.py","pattern":"int\\(sel\\.sum\\(\\)\\) < (1500)","group":1,"unique":True}}
q["encoder_m_samples"]={"category":"result","description":"posterior samples per muon in the encoder","source":{"kind":"json","file":"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/per_event_posterior.json","path":["per_muon","m_samples"]}}
json.dump(q,open(p,"w",encoding="utf-8"),ensure_ascii=False,indent=1)
print("quantities",len(q))
