import yaml,json,csv,re
def collapse(s): return re.sub(r"\s+"," ",s).strip()
raw=open('C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex',encoding='utf-8').read(); paper=collapse(raw)
rows={r['occ_id']:r for r in csv.DictReader(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/occurrences.csv',encoding='utf-8'))}
pos=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/occurrences_pos.json',encoding='utf-8'))
p='C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml'; d=yaml.safe_load(open(p,encoding='utf-8'))
ids=['occ_0152','occ_0153','occ_0154','occ_0155','occ_0156','occ_0157','occ_0158','occ_1002','occ_1003','occ_1004','occ_1005']
qmap={'occ_0152':'ftail','occ_0153':'n_train_anchors','occ_0154':'train_seconds','occ_0155':'gpu_model','occ_0156':'loss_initial','occ_0157':'step_one','occ_0158':'loss_final','occ_1002':'ftail','occ_1003':'n_train_anchors','occ_1004':'train_seconds','occ_1005':'gpu_model'}
new=[]
for oid in ids:
    r=rows[oid]; text=r['text']; p0=int(pos[oid])
    assert raw[p0:p0+len(text)]==text,(oid,raw[p0:p0+len(text)],text)
    if oid=='occ_0157':
        anchor='from $2.68$ at step 1'
        assert paper.count(anchor)==1 and anchor.count('1')==1
    else:
        anchor=None
        for L in (25,40,60,85,120,170,240):
            s=max(0,p0-L)
            while s>0 and not raw[s-1].isspace(): s-=1
            for E in (5,12,25,45,70,100,140,190,250):
                e=min(len(raw),p0+len(text)+E)
                while e<len(raw) and not raw[e].isspace(): e+=1
                cand=collapse(raw[s:e])
                if paper.count(cand)==1 and cand.count(text)==1 and len(cand.split())>=3:
                    anchor=cand; break
            if anchor: break
        assert anchor,(oid,text)
    new.append({'quantity':qmap[oid],'anchor':anchor,'text':text,'nth':1,'round':'int' if text in ('12','4080') else 'auto','section':r['section']})
    print(oid,text,'->',repr(anchor))
before=len(d['occurrences'])
d['occurrences']=[o for o in d['occurrences'] if collapse(o['anchor']) in paper]
print('removed stale',before-len(d['occurrences']))
d['occurrences'].extend(new)
for o in d['occurrences']:
    if o['quantity']=='train_seconds': o['text']='80'
qs=d['quantities']
qs['train_seconds']['description']='wall-clock training time in seconds, rounded to 10 s; the raw measurement is 77.8 s'
qs['train_seconds']['source']={'kind':'json','file':'C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/training_walltime.json','path':['wall_s_rounded_10']}
qs['train_seconds'].pop('reason',None)
qs['gpu_model']={'category':'structural','reason':'GPU model identifier (RTX 4080 Laptop), not a measurement'}
yaml.safe_dump(d,open(p,'w',encoding='utf-8'),sort_keys=False,allow_unicode=True,width=1000)
print('occ',len(d['occurrences']),'q',len(d['quantities']))
