
import json, os
d=json.load(open(r'C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T6/H6_dataset_build.json',encoding='utf-8'))
tot=0
for k,r in d['records'].items():
    s=r['selection']; rows=r['rows']; tr=r['transfer']; g=r['golden_med_sigma68']
    gv=''
    if g:
        v=g['pass_dxy_eq_1']; c0=v['cell_0']
        gv=f"{v['all']['med']:.6g}/{v['all']['sigma68']:.6g} cell0 {c0['med']:.6g}/{c0['sigma68']:.6g} N={v['n_used']}"
    print(k, 'ev=',r['events']['read'], 'mu=',s['n_muon_objects'],
          'steps=', list(s['steps'].values()), 'rows=',rows['total'],'pass=',rows['pass_dxy'],
          'by_split=',rows['by_split'],'pass_dxy_by_split=',rows['pass_dxy_by_split'],
          'sz=',r['output']['total_size_bytes'],'bytes=',tr['bytes'],'req=',tr['requests'],
          'wall=',tr['total_wall_s'],'proc=',tr['process_s'],'read=',tr['read_s'])
    print('   status',r['status'],'spot',r['spot_check']['pass'],'golden',r['golden_recompute']['pass'],
          'checks_all', all(v is True for kk,v in r['checks'].items() if isinstance(v,bool)),
          'manifest_sha',r['output']['manifest_sha256'][:16],'golden_sha',r['output']['golden_sha256'][:16])
    print('   golden pass_dxy_eq_1:', gv)
print('TOTALS',json.dumps(d['totals'],ensure_ascii=False))
# golden files structural check
for k in d['records']:
    p=f'D:/otus_program_data/otus_fastsim/datasets/sim1235x_muons_v1/{k}/golden_values.json'
    g=json.load(open(p,encoding='utf-8'))
    v=g['r_k']['samples']['pass_dxy_eq_1']
    print(k,'golden cells',len(v['cells']),'outside',v.get('outside_grid',{}).get('N'),'variants',list(g['r_k']['samples']))
print('disk_bytes', sum(os.path.getsize(os.path.join(dp,f)) for dp,_,fs in os.walk(r'D:/otus_program_data/otus_fastsim/datasets/sim1235x_muons_v1') for f in fs))
