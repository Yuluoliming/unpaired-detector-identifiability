import json,sys
sys.stdout.reconfigure(encoding='utf-8')
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V5_3_fsr_gen.json',encoding='utf-8'))
print(json.dumps(d,indent=1)[:1800])
a=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V5_cz_diagnosis.json',encoding='utf-8'))
print('attrib',json.dumps(a.get('attribution'))[:600]); print('tests1',json.dumps(a.get('tests',{}).get('1a_own_entry_roundtrip'))[:400]); print('fsr_eff',json.dumps(a.get('fsr_effect_on_closure_pp')))