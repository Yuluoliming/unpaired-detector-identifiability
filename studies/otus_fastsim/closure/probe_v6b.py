import json
m=json.load(open('D:/otus_program_data/otus_fastsim/truth/embed_v1/manifest_jpsi.json',encoding='utf-8'))
print(json.dumps(m,indent=1)[:3500])