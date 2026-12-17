import json,sys
sys.stdout.reconfigure(encoding='utf-8')
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V7_closure.json',encoding='utf-8'))
print('keys',list(d.keys()))
print(json.dumps(d.get('d20_items_1_3'),indent=1)[:2500])
print('n_os_sequence',json.dumps(d.get('ups',{}).get('n_os_sequence'))[:600])
print('n_os_convergence',json.dumps(d.get('ups',{}).get('n_os_convergence'))[:400])
print('caveats',json.dumps(d.get('caveats'))[:800])