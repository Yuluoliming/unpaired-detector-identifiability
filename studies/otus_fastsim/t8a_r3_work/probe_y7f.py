
import json,sys
sys.stdout.reconfigure(encoding='utf-8')
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r3/Y7_uncorrected.json',encoding='utf-8'))
for k,v in d['resonances'].items():
    print('==',k)
    print(' components:',json.dumps(v['components'],ensure_ascii=False)[:700])
    for est in ('M1','M2'):
        m=v['merged'][est]
        print(' ',est,'window_pred',m.get('window_pred'),'window_data',m.get('window_data'))
    print(' summary:',json.dumps(v['summary'],ensure_ascii=False)[:500])
    print(' per_cell n:',len(v['per_cell']),'labels',v['labels'])
