import json
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v26_meanlim/hist_validation.json'))
for reg,blk in d['regions'].items():
 rows=blk.get('rows',[])
 print(reg,len(rows),[(r['ieta'],r['ipt']) for r in rows])
