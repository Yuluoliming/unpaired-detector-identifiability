import json
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7a/J8_eval/B0__12354.json'))
e=d['evaluations']['B']
print(json.dumps({'total':d['timing_seconds'],'cut_timing':e['timing_seconds'],'n_events':[e.get('n_events_a'),e.get('n_events_b')],'halves':{k:e['halves'][k] for k in ('n_a','n_b') if k in e['halves']}},indent=1))
