import json
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fit_report_v26_walltime_r1.json',encoding='utf-8'))
print({k:d[k] for k in ('steps','n_pairs','wall_s','sig_hi_a','bins_used','final_loss')})
print('ckpt',__import__('os').path.getsize('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/neural_response_v26_walltime_r1.pt'))
