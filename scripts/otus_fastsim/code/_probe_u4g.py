import json
d = json.load(open(r'C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify\T8a\U4_old_repro.json'))
print(json.dumps(d['legacy_problem_list']['z'], indent=1)[:2500])
