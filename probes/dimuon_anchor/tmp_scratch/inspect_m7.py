import yaml,json
d=yaml.safe_load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml',encoding='utf-8'))
q=d['quantities']
out=[]
for k in q:
    if 'paired' in k or 'bootstrap' in k or 'delivered' in k or k.startswith('ci_'):
        out.append((k,q[k]))
for k in ['map_angle_scale_rad','pair_pt_rms_pct','lab_angle_rms_rad','n_recorded_values']:
    out.append((k,q.get(k)))
open('C:/Users/AhrixMarin/Desktop/otus_program/probes/dimuon_anchor/tmp_scratch/m7q.json','w',encoding='utf-8').write(json.dumps(out,ensure_ascii=False,indent=1))
print(len(out))
