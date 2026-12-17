import json, collections
p = r'C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify\T8a\U4_old_repro.json'
d = json.load(open(p))
print('top keys:', list(d.keys()))
g = d['grid']; print('grid:', {k: v for k, v in g.items() if not isinstance(v, list)})
print('regions:', {k: (v.get('n_cells'), v.get('n_usable')) for k, v in d['regions'].items()})
cells = d['cells']
print('cells type:', type(cells), len(cells))
cj = cells['jpsi'] if isinstance(cells, dict) else None
print('cell keys:', list(cj[0].keys()) if cj else None)
print('cell0:', json.dumps(cj[0], indent=1)[:1200] if cj else None)
uc = d['upstream_comparison']
print('upstream_comparison keys:', list(uc.keys())[:10])
for k in uc:
    v = uc[k]
    print(k, '->', json.dumps(v)[:400] if not isinstance(v, list) else f'list len {len(v)}')
lp = d['legacy_problem_list']
print('legacy_problem_list type:', type(lp), len(lp) if hasattr(lp, '__len__') else '')
print(json.dumps(lp[:3] if isinstance(lp, list) else lp, indent=1)[:800])
print('fit_kernel:', json.dumps(d['fit_kernel'])[:600])
