import json
sc=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fig_anchor_scaling_analytic.json',encoding='utf-8'))
print(json.dumps(sc.get('k4'),ensure_ascii=False,indent=1))
print('median_k', json.dumps(sc.get('curve',{}).get('median_over_floor',{}),ensure_ascii=False)[:250])
print('median_reaches', sc.get('median_reaches_1p4_at_k'))
print('caption', json.dumps(sc.get('caption_values'),ensure_ascii=False,indent=1))