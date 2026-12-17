import json
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/check_result.json',encoding='utf-8'))
for u in d['unmapped']: print(u['occ_id'],u['line'],repr(u['text']),u['paper'],u['section'])
