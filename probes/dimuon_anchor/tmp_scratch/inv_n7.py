import csv
rows=list(csv.DictReader(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/occurrences.csv',encoding='utf-8')))
for r in rows:
 if 368 <= int(r['line']) <= 497:
  print(r['occ_id'], r['line'], r['env'], repr(r['text']), '|', r['context'][:70].replace('\n',' '))
