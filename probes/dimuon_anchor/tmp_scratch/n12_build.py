# -*- coding: utf-8 -*-
import json
from pathlib import Path
ROOT=Path.cwd()

Q={
"dataset_size_gb":{"category":"input","description":"compressed size of the pair-level dataset, GB","source":{"kind":"unsourced","description":"3.5 GB","reason":"D:/otus_program_data/dimuon_anchor/datasets/dimuon_pairs_v1/manifest.json shards sum to 3687.49 MB (3.687 GB decimal, 3.43 GiB); no artifact records 3.5 GB"}},
"closure_soft_in":{"category":"result","description":"training-consistent arm passes in the 12 in-sample J/psi cells","source":{"kind":"json","file":"C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/closure_split_v26.json","path":["soft_in"]}},
"closure_soft_out":{"category":"result","description":"training-consistent arm passes in the 24 held-out slices","source":{"kind":"json","file":"C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/closure_split_v26.json","path":["soft_out"]}},
"closure_hist_in":{"category":"result","description":"delivered arm passes in the 12 in-sample J/psi cells","source":{"kind":"json","file":"C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/closure_split_v26.json","path":["hist_in"]}},
"closure_hist_out":{"category":"result","description":"delivered arm passes in the 24 held-out slices","source":{"kind":"json","file":"C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/closure_split_v26.json","path":["hist_out"]}},
"scale_ladder_0":{"category":"input","description":"first component scale ratio r_0","source":{"kind":"json","file":"C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/checkpoint_arch_v26.json","path":["scale_ladder",0]}},
"scale_ladder_1":{"category":"input","description":"second component scale ratio r_1","source":{"kind":"json","file":"C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/checkpoint_arch_v26.json","path":["scale_ladder",1]}},
"n_recorded_values":{"category":"result","description":"number of recorded values reproduced by the closure rerun","source":{"kind":"text","file":"C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/STATUS.md","pattern":"727 occurrences / (554) quantities","group":1,"unique":True}},
"cms_doi_prefix":{"category":"input","description":"CERN Open Data DOI prefix 10.7483","source":{"kind":"constant","value":10.7483,"note":"DOI 10.7483/OPENDATA.CMS.LVG5.QT81, cited as cmsopendata"}},
"aod_parent_6004":{"category":"input","description":"CERN Open Data AOD parent record 6004","source":{"kind":"constant","value":6004,"note":"CERN Open Data record 6004"}},
"aod_parent_6030":{"category":"input","description":"CERN Open Data AOD parent record 6030","source":{"kind":"constant","value":6030,"note":"CERN Open Data record 6030"}},
"bootstrap_interval_low":{"category":"result","description":"lower end of the 16-84% bootstrap interval on the two-sigma pass count","source":{"kind":"unsourced","description":"17","reason":"docs/CURRENT_VALUES.md cites closure_uncertainties.json for the interval, but that artifact has no seed-bootstrap interval; q14_error_budget.json has only per-seed base counts"}},
"bootstrap_interval_high":{"category":"result","description":"upper end of the 16-84% bootstrap interval on the two-sigma pass count","source":{"kind":"unsourced","description":"22","reason":"docs/CURRENT_VALUES.md cites closure_uncertainties.json for the interval, but that artifact has no seed-bootstrap interval; q14_error_budget.json has only per-seed base counts"}},
"bootstrap_range_low":{"category":"result","description":"minimum two-sigma pass count over the six seed maps","source":{"kind":"unsourced","description":"16","reason":"docs/CURRENT_VALUES.md cites closure_uncertainties.json for the range, but that artifact has no bootstrap output; q14_error_budget.json has only per-seed base counts"}},
"bootstrap_range_high":{"category":"result","description":"maximum two-sigma pass count over the six seed maps","source":{"kind":"unsourced","description":"27","reason":"docs/CURRENT_VALUES.md cites closure_uncertainties.json for the range, but that artifact has no bootstrap output; q14_error_budget.json has only per-seed base counts"}},
"five_check_gate":{"category":"result","description":"five-check reproducibility gate","source":{"kind":"unsourced","description":"five-check gate","reason":"no artifact defines or records the five gate components (kernel, estimator, anchors, closure, throughput); work/expand_methods.py is an old draft, not evidence"}},
"ratio_minus_one":{"category":"structural","description":"minus-one offset in the closure pass formula; definitional"},
"two_estimators":{"category":"structural","description":"two closure estimators; protocol count, not a measurement"},
"one_over_sqrt":{"category":"structural","description":"one over square root in the truth-bootstrap error; definitional"},
"unit_coefficient":{"category":"structural","description":"unit coefficient in a(eta)=a0(1+s eta^2); definitional"},
"bootstrap_p16":{"category":"structural","description":"16th percentile label of the seed bootstrap; percentile convention, not a measurement"},
"bootstrap_p84":{"category":"structural","description":"84th percentile label of the seed bootstrap; percentile convention, not a measurement"}
}

A={
"0950":("dataset_n_events","int"),"0951":("n_pairs","int"),"0952":("dataset_n_shards","int"),"0953":("dataset_size_gb","auto"),"0954":("ss_n_pairs","int"),
"0955":("three_sigma","auto"),"0956":("threshold_rel_sigma_text","auto"),"0957":("threshold_yield","auto"),"0958":("z_removed","auto"),"0959":("z_slices","auto"),
"0960":("two_muons","auto"),"0961":("four_vectors","auto"),"0962":("lab_angle_rms_rad","auto"),"0963":("roundtrip_bound","auto"),"0964":("mass_tolerance","auto"),
"0965":("pair_pt_median","auto"),"0966":("muon_pt_truth","auto"),"0967":("muon_pt_rebuilt_high","auto"),"0968":("muon_pt_rebuilt_low","auto"),
"0969":("four_inputs","auto"),"0970":("logpt_divisor","auto"),"0971":("three_hidden_layers","auto"),"0972":("hidden_units","auto"),"0973":("five_heads","auto"),
"0974":("k_components","auto"),"0975":("one_core_scale","auto"),"0976":("three_correlation_factors","auto"),
"0977":("mu_max_1","auto"),"0978":("mu_max_2","auto"),"0979":("mu_max_3","auto"),
"0980":("sig_lo_1","auto"),"0981":("sig_lo_2","auto"),"0982":("sig_lo_3","auto"),
"0983":("sig_hi_1","auto"),"0984":("sig_hi_2","auto"),"0985":("sig_hi_3","auto"),
"0986":("corr_tanh","auto"),"0987":("scale_ladder_0","auto"),"0988":("scale_ladder_1","auto"),
"0989":("n_params_network","int"),"0990":("threshold_min_count","int"),"0991":("s_mu_mev","auto"),"0992":("adam_lr","auto"),"0993":("steps","int"),
"0994":("truth_pairs","int"),"0995":("ftail","auto"),"0996":("n_train_anchors","int"),"0997":("train_seconds","auto"),
"0998":("ratio_minus_one","auto"),"0999":("two_estimators","auto"),
"1000":("closure_soft_pass","auto"),"1001":("closure_total","auto"),"1002":("closure_soft_in","auto"),"1003":("n_train_anchors","auto"),
"1004":("closure_soft_out","auto"),"1005":("heldout_n","auto"),"1006":("closure_hist_pass","auto"),"1007":("closure_total","auto"),
"1008":("closure_hist_in","auto"),"1009":("n_train_anchors","auto"),"1010":("closure_hist_out","auto"),"1011":("heldout_n","auto"),
"1012":("one_over_sqrt","auto"),"1013":("tail_prior_pct","auto"),"1014":("unc_median_pct","auto"),"1015":("six_seeds_structural","auto"),
"1016":("unc_median_seed_pct","auto"),"1017":("two_sigma_label","auto"),"1018":("two_sigma_pass","auto"),"1019":("closure_total","auto"),
"1020":("two_sigma_pass_seed","auto"),"1021":("six_seeds_structural","auto"),"1022":("two_sigma_pass_seed","auto"),
"1023":("bootstrap_p16","auto"),"1024":("bootstrap_p84","auto"),
"1025":("bootstrap_interval_low","auto"),"1026":("bootstrap_interval_high","auto"),"1027":("bootstrap_range_low","auto"),
"1028":("two_sigma_pass_seed","auto"),"1029":("closure_total","auto"),
"1030":("five_parameter_family","auto"),"1031":("unit_coefficient","auto"),"1032":("two_angular_widths","auto"),
"1033":("n_recorded_values","int"),"1034":("five_check_gate","auto"),"1035":("cms_doi_prefix","auto"),"1036":("dataset_n_events","int"),
"1037":("aod_parent_6004","int"),"1052":("closure_total","auto"),"1053":("aod_parent_6030","int")
}
A={k:list(v) for k,v in A.items()}
ROOT_TMP=ROOT/"tmp"
(ROOT_TMP/"n12_q.json").write_text(json.dumps(Q,ensure_ascii=False,indent=1),encoding="utf-8")
(ROOT_TMP/"n12_map.json").write_text(json.dumps(A,ensure_ascii=False,indent=1),encoding="utf-8")
print("Q",len(Q),"A",len(A))
