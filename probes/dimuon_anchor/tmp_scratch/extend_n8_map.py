# -*- coding: utf-8 -*-
import json
p="C:/Users/AhrixMarin/Desktop/otus_program/probes/dimuon_anchor/tmp_scratch/n8_map.json"; m=json.load(open(p,encoding="utf-8"))
add={
"occ_0548":"nuisance_pass_spread","occ_0549":"arm_deficit_min","occ_0550":"arm_deficit_max",
"occ_0551":"seven_arms","occ_0552":"arm_median_low","occ_0553":"peak_shift_core_mev",
"occ_0554":"peak_shift_double_mev","occ_0555":"peak_shift_vertex_mev","occ_0556":"one_mev_binning",
"occ_0557":"fwhm_model","occ_0558":"fwhm_data_raw_69p9","occ_0559":"fwhm_model_narrower_pct",
"occ_0560":"fwhm_model","occ_0561":"fwhm_data_order1","occ_0562":"fwhm_data_order2",
"occ_0563":"fwhm_data_order3","occ_0564":"fwhm_offset_order1","occ_0565":"fwhm_offset_order2",
"occ_0566":"fwhm_offset_order3","occ_0567":"fwhm_gauss_offset","occ_0568":"n_train_anchors",
"occ_0569":"fwhm_peakheight","occ_0570":"fwhm_density_mixture","occ_0571":"fwhm_excess_over_model",
"occ_0572":"fwhm_model","occ_0573":"fwhm_sigma_constant","occ_0574":"per_cell_fwhm_over_sigma",
"occ_0575":"n_cells_usable","occ_0576":"two_width_definitions","occ_0577":"two_width_definitions",
"occ_0578":"fwhm_density_mixture","occ_0579":"fwhm_data_order3","occ_0580":"fwhm_data_order1",
"occ_0581":"estimator_diff_low","occ_0582":"estimator_diff_high"}
for k,v in add.items(): m[k]=[v,"auto"]
json.dump(m,open(p,"w",encoding="utf-8"),ensure_ascii=False,indent=1)
print("map",len(m))
sup={"occ_1038":["threshold_min_count","auto"],"occ_1039":["encoder_m_samples","auto"]}
json.dump(sup,open("C:/Users/AhrixMarin/Desktop/otus_program/probes/dimuon_anchor/tmp_scratch/n5n6_supp.json","w",encoding="utf-8"),ensure_ascii=False,indent=1)
print("supp",len(sup))
