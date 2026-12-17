
import json,sys,os
sys.stdout.reconfigure(encoding='utf-8')
def show(p, keys=None):
    if not os.path.exists(p): print(p,'MISSING'); return
    d=json.load(open(p))
    print('==',p,os.path.getsize(p))
    print(' keys',list(d.keys())[:25])
    for k in ('status','task','step','region','generated_at','generated_at_local','wall_s','approximation','note'):
        if k in d: print(' ',k,'=',json.dumps(d[k],ensure_ascii=False)[:300])
    return d
d6=show('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r3/Y6_estimators.json')
d7=show('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r3/Y7_uncorrected.json')
d8=show('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r3/L8_fsroff_world.json')
print('L7 exists', os.path.exists('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r3/L7_world_size.json'))
print('l7l8 files:', sorted(os.listdir('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t8a_r3_l7l8'))[:30] if os.path.isdir('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t8a_r3_l7l8') else 'no dir')
print('y6y7 files:', sorted(os.listdir('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t8a_r3_y6y7'))[:20] if os.path.isdir('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t8a_r3_y6y7') else 'no dir')
