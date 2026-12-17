import json,sys
sys.stdout.reconfigure(encoding='utf-8')
p=r'C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify\T8a-r2\W5_z_fsr.json'
d=json.load(open(p,encoding='utf-8'))
print('TOP', list(d.keys()))
for k in d:
    v=d[k]
    if isinstance(v,dict): print(k,'->',list(v.keys()))
    elif isinstance(v,list): print(k,'-> list',len(v))
    else: print(k,'->',v)
print()
for k in ('e_prime','generator_vs_eprime','o_vs_e'):
    print('==',k,'==')
    print(json.dumps(d.get(k),ensure_ascii=False)[:1500])
print('== qed_off ==')
print(json.dumps(d.get('qed_off'),ensure_ascii=False)[:1800])