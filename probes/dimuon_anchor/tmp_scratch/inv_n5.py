import csv
rows=[r for r in csv.DictReader(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/occurrences.csv',encoding='utf-8')) if r['section']=='Data, anchors and response model']
print(len(rows))
for r in rows:
    print(r['occ_id'],r['line'],r['env'],repr(r['text']),'|',r['context'])