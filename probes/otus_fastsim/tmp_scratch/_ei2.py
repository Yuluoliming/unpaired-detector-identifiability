import json, glob, os
for p in sorted(glob.glob('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7a/J8_eval/*.json')):
    d=json.load(open(p, encoding='utf-8'))
    ei=d.get('event_identity') or {}
    print(os.path.basename(p), json.dumps(ei)[:220])

