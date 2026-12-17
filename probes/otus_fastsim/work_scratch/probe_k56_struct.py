import json
k6 = json.load(open(r'C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4c/K6_fsr_impact_per_cell.json'))
k5 = json.load(open(r'C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4c/K5_crosscheck.json'))
def walk(d, pre='', depth=0):
    if depth>2: return
    if isinstance(d, dict):
        for k,v in list(d.items())[:14]:
            t = type(v).__name__
            n = len(v) if isinstance(v,(list,dict)) else ''
            print(f'{pre}{k}: {t} {n}')
            if isinstance(v,(dict,)) and depth<2: walk(v, pre+'  ', depth+1)
print('=== K6 top'); walk(k6)
print('=== K5 top'); walk(k5)