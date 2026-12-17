import json, glob, os
for p in sorted(glob.glob('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7a/J8_eval/*.json')):
    d=json.load(open(p, encoding='utf-8'))
    e=d['evaluations']['B']
    ds=d['dataset']
    print(os.path.basename(p), '|', ds.get('name'), '| rows_after_split', ds.get('n_rows_after_split'), '| coll', e.get('event_identity',{}).get('collision_fraction') if isinstance(e.get('event_identity'),dict) else None, '| evA', e.get('n_events_a'), '| evB', e.get('n_events_b'), '| git', d['git']['short'], d['git']['dirty'])

