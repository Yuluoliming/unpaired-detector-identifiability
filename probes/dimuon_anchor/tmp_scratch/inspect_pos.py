import json
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/occurrences_pos.json',encoding='utf-8'))
print(type(d), len(d))
k=list(d)[:5]
for x in k: print(x,d[x])
