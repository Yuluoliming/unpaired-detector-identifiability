import yaml,json
d=yaml.safe_load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml',encoding='utf-8'))
for o in d['occurrences']:
    if o['quantity'] in ('pronoun_one','four_parameter_analysis') or o['quantity'].startswith('post_'):
        print(json.dumps(o,ensure_ascii=False,indent=1))
