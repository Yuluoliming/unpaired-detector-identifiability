import yaml
m=yaml.safe_load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml',encoding='utf-8'))
want=['seven_arms','quoted_unsupported_range','one_slice_gated','two_numbers_structural','ten_percent_band','bootstrap_p16','bootstrap_p84','power_80pct','one_third_numerator','two_attempts']
for o in m['occurrences']:
    if o['quantity'] in want:
        print('---',o['quantity'],o['section'],'text=',o['text'])
        print(o['anchor'][:150])
