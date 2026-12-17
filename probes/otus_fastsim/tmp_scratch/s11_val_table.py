import json, pathlib
root = pathlib.Path('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7b/S11_eval')
rows = []
for p in sorted(root.glob('*__val.json')):
    o = json.loads(p.read_text(encoding='utf-8'))
    ev = o['evaluations']['Bprime']
    e = ev['evaluation'] if 'evaluation' in ev else ev
    c1 = e['C1']['summary']; c2 = e['C2']['summary']; c3 = e['C3']['summary']; c4 = e['C4']['summary']
    rows.append((o['model']['name'], ev['n_a'], ev['n_b'], c1['n_cells_exceed_f3'], c1['n_cells_exceed_f5'], c2['n_groups_pass'], c3['n_cells_exceed'], round(c4['z_median'],4), round(c4['z_max'],3)))
for r in rows: print('%-6s n_a=%7d n_b=%7d C1 %2d/%2d C2 %d/8 C3 %2d C4med %8.4f C4max %8.3f' % r)