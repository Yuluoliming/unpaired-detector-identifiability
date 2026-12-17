
import csv
rows={r['quantity']:r for r in csv.DictReader(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/cv_crosscheck.csv',encoding='utf-8'))}
for q in ['a0_marginal','s_phi_marginal','n_params_network','z_ref_sigma','gauge_ks_gap','gauge_w1_gap','gauge_w_gap','sigma_phi_over_a0','scaling_best4','psi2s_ratio','ups_ratio','mass_independence_cells']:
    r=rows[q]; print(q,r['computed'],r['verdict'],r['cv_rows'],r['note'])
