import csv
rows=list(csv.DictReader(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/occurrences.csv',encoding='utf-8')))
print(rows[0].keys()); print(rows[0])
for r in rows:
 if r.get('line') in ('380','387','964') and r.get('section','').startswith('What') or r.get('line')=='964':
  print(r)
