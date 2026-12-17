import json
d = json.load(open(r'C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify\T8a\U0_data_source_branches.json'))
print(json.dumps(d, indent=1)[:4000])
