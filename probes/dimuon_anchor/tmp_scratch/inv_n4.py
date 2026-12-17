import csv, json
rows=list(csv.DictReader(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/occurrences.csv',encoding='utf-8')))
for sec in ['Abstract','Introduction']:
    print('====',sec)
    for r in rows:
        if r['section']==sec:
            print(r['occ_id'], 'L'+r['line'], r['env'], repr(r['text']), '|', r['context'][:150])
