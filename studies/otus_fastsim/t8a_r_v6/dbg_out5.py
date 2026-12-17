import json,sys
sys.stdout.reconfigure(encoding='utf-8')
o=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r3/Y8_t4e1_check.json',encoding='utf-8'))
print(json.dumps(o['q1_field_provenance']['fields'],ensure_ascii=False,indent=1))
print(json.dumps(o['q1_field_provenance']['question'],ensure_ascii=False))
print('chain:',json.dumps(o['q1_field_provenance']['generation_chain'],ensure_ascii=False,indent=1)[:1500])
print('q2 question:',json.dumps(o['q2_ratios']['question'],ensure_ascii=False))
print('by_eta_sign:',json.dumps(o['q2_ratios']['by_eta_sign'],ensure_ascii=False,indent=1)[:2000])
