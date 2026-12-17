import json,sys
sys.stdout.reconfigure(encoding='utf-8')
o=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r3/Y8_t4e1_check.json',encoding='utf-8'))
for f in o['files']:
    print(f['sha256'], f['bytes'], f['path'])
