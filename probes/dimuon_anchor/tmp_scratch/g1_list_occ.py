import json
r=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/check_result.json',encoding='utf-8'))
rows=r['results']
for q in ['network_only','family_only','paired_fraction_neural_better','paired_mean_diff','family_hist_pass','family_hist_pct','family_hist_median','family_hist_mean','family_soft_median','family_mean_log_sq','family_advantage_ratio','sign_flip_p','res_family_train_pct','w_mu_one','mcnemar_p']:
    print('---',q)
    for x in rows:
        if x.get('quantity')==q:
            print(x.get('line'),x.get('text'),x.get('status'),(x.get('anchor') or '')[:100])
