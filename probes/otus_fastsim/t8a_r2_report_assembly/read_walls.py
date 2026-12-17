import json,sys,os
sys.stdout.reconfigure(encoding='utf-8')
d=os.path.join(r'C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify','T8a-r2')
for f in ('W1_unit_test.json','W2_z_cells.json','W3_upsilon_full.json'):
    j=json.load(open(os.path.join(d,f),encoding='utf-8'))
    print('==',f, 'KEYS', list(j.keys()))
    for k,v in j.items():
        if ('wall' in k.lower() or 'elapsed' in k.lower()) and not isinstance(v,(dict,list)): print('   ',k,'=',v)
        if k=='runtime': print('   runtime', v)
w=json.load(open(os.path.join(r'C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\t8a_r2_w3_hist','ups1s_1S_plain.json'),encoding='utf-8'))
print('W3chain', {k:w[k] for k in w if not isinstance(w[k],(list,dict))})