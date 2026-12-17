import json,re
q=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/pair_matrix_cov.json'))
def walk(o,path=''):
    if isinstance(o,dict):
        for k,v in o.items(): walk(v,path+'.'+str(k))
    elif isinstance(o,list):
        for i,v in enumerate(o[:5]): walk(v,path+'['+str(i)+']')
    else:
        s=str(o)
        if re.search(r'0\.4|0\.004|variance|azimuth',path,re.I) or (isinstance(o,(int,float)) and 0.003<abs(o)<0.005):
            print(path,'=',s[:200])
walk(q)
print('--- keys comparison toy')
print(json.dumps(q['comparison']['toy_paper'],indent=1)[:2000])
