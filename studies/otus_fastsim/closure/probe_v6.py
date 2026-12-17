import numpy as np, json, glob, os
fs=sorted(glob.glob('D:/otus_program_data/otus_fastsim/truth/embed_v1/jpsi/*__nominal.npz'))[:2]
for f in fs:
    d=np.load(f)
    print(f, list(d.keys()))
    for k in d.keys():
        try: print('  ',k,d[k].dtype,d[k].shape)
        except: pass
m=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V6_embed.json',encoding='utf-8'))
print('V6 keys', list(m.keys()))
print('regions', list(m.get('regions',{}).keys()))