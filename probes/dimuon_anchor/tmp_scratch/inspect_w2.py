import json
f=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fwhm_systematics.json',encoding='utf-8'))
print(json.dumps({k:f[k] for k in ['window_MeV','n_data','n_sim','models']},ensure_ascii=False,indent=1))
print('core keys',list(f['core_shape'].keys()))
for k in ['data_core','sim_core','double_gauss_data','double_gauss_sim','double_gauss_fwhm_ratio']:
    print(k,f['core_shape'].get(k))
s=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/samesign_background.json',encoding='utf-8'))
print('SS keys',list(s.keys()))
print(json.dumps(s,ensure_ascii=False,indent=1)[:3000])
