import json
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/anchoring/summary.json',encoding='utf-8'))
print(type(d), list(d)[:20] if isinstance(d,dict) else len(d))
def walk(o,p='',depth=0):
    if depth>4: return
    if isinstance(o,dict):
        for k,v in list(o.items())[:8]:
            print('  '*depth, p+'/'+k, type(v).__name__, (len(v) if hasattr(v,'__len__') else ''))
            walk(v,p+'/'+k,depth+1)
    elif isinstance(o,list) and o:
        print('  '*depth, p+'[0]',type(o[0]).__name__)
        walk(o[0],p+'[0]',depth+1)
walk(d)
