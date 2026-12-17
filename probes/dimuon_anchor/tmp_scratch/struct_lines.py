import json
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/check_result.json',encoding='utf-8'))
want={'seven_arms','quoted_unsupported_range','one_slice_gated','two_numbers_structural','ten_percent_band','bootstrap_p16','bootstrap_p84','power_80pct','one_third_numerator','two_attempts'}
for r in d['results']:
    if r['quantity'] in want:
        print(r['quantity'],r['line'],'text',r['text'],'|',r.get('detail','')[:160])
