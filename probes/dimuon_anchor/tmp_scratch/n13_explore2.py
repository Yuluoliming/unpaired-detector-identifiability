
import json
cr=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/check_result.json',encoding='utf-8'))
print(json.dumps(cr.get('same_quantity_different_values'),indent=1,ensure_ascii=False)[:4000])
print(list(cr.keys()))
