import json,os,sys
sys.stdout.reconfigure(encoding='utf-8')
p=r'C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify\T8a-r2\W5_z_fsr.json'
print('size', os.path.getsize(p))
d=json.load(open(p,encoding='utf-8'))
print('wall', json.dumps(d['wall_breakdown'],ensure_ascii=False))
g=d['generators']
print('gen keys', list(g.keys()))
pk=g.get('pairwise_ks_60_120')
print('pairwise n', len(pk) if isinstance(pk,dict) else pk)
if isinstance(pk,dict):
    for k,v in list(pk.items())[:12]: print('  ',k,v)
ep=d['e_prime']
print('fit chi2', {cs:{kk:(ep['fits'][kk][cs] or {}).get('chi2_ndf') for kk in ('O','E_nominal','E_prime')} for cs in ('set7',)})
f7=ep['fits']['O']['set7']
print('O set7 keys', list(f7.keys()))