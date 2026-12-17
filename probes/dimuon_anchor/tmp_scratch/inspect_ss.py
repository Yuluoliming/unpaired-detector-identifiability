import json,glob,os
m=json.load(open('D:/otus_program_data/dimuon_anchor/datasets/dimuon_pairs_ss_v1/manifest.json',encoding='utf-8'))
print(json.dumps(m,ensure_ascii=False,indent=1)[:2000])
print('os shards',len(glob.glob('D:/otus_program_data/dimuon_anchor/datasets/dimuon_pairs_v1/part-*.npz')))
print('ss shards',len(glob.glob('D:/otus_program_data/dimuon_anchor/datasets/dimuon_pairs_ss_v1/part-*.npz')))
print('os first bytes',os.path.getsize(glob.glob('D:/otus_program_data/dimuon_anchor/datasets/dimuon_pairs_v1/part-*.npz')[0]))
