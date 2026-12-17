import csv,json
rows=list(csv.DictReader(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/occurrences.csv',encoding='utf-8')))
print(rows[0].keys(),len(rows))
for r in rows:
 if r['section'] in ('sec:training','sec:architecture') or 'train' in r.get('context',''):
  pass
for r in rows[95:125]: print(r)
