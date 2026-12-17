import json,sys
sys.stdout.reconfigure(encoding='utf-8')
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r3/L8_fsroff_world.json',encoding='utf-8'))
print("TOP:",list(d.keys()))
print(json.dumps({k:v for k,v in d.items() if k not in ('cells','per_cell','inputs')},ensure_ascii=False,indent=1)[:3000])
