import json
m=json.load(open('D:/otus_program_data/otus_fastsim/datasets/sim1235x_muons_v1/12357_W3JetsToLNu/manifest.json',encoding='utf-8'))
print('sel_counts keys:',list(m['selection_counts'].keys()))
print('timing:',json.dumps(m['timing'],ensure_ascii=False))
print('source.transferred:',json.dumps(m['source']['transferred'],ensure_ascii=False))