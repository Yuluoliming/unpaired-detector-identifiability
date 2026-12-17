import yaml,json,shutil
p='C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml'
shutil.copyfile(p,p+'.bak_r1')
d=yaml.safe_load(open(p,encoding='utf-8'))
paper=open('C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex',encoding='utf-8').read()
old='120~s'; new='80~s on an RTX~4080 Laptop GPU'
n=0
for o in d['occurrences']:
    a=o.get('anchor','')
    if old in a:
        a2=a.replace(old,new)
        assert paper.count(a2)==1,(o['quantity'],a2,paper.count(a2))
        o['anchor']=a2; n+=1
        if o['quantity']=='train_seconds': o['text']='80'
print('reanchored',n)
q=d['quantities']['train_seconds']
q['description']='wall-clock training time in seconds, rounded to 10 s; the raw measurement is 77.8 s'
q['source']={'kind':'json','file':'C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/training_walltime.json','path':['wall_s_rounded_10']}
q.pop('reason',None)
yaml.safe_dump(d,open(p,'w',encoding='utf-8'),sort_keys=False,allow_unicode=True,width=1000)
print('done')
