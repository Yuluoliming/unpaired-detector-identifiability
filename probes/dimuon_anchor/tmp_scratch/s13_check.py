import json, pathlib, re
f = json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fig_fisher_analytic.json', encoding='utf-8'))
sc = json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fig_anchor_scaling_analytic.json', encoding='utf-8'))
nj = json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/numeric_jacobian_fixed.json', encoding='utf-8'))
print('fisher ratio', f.get('ratio_weakest_to_strongest'))
print('weakest', f.get('weakest_composition_pct'))
print('strongest', f.get('strongest_composition_pct'))
print('scaling k4 best', sc.get('k',{}).get('4') if isinstance(sc.get('k'),dict) else sc.get('k_4'))
print('scaling keys', list(sc.keys())[:20])
print('numeric marginal', nj.get('marginal_pct'))
print('negative_phi', nj.get('negative_phi'))
print('acceptance', nj.get('acceptance'))
paper = pathlib.Path('C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex').read_text(encoding='utf-8')
for pat in ['cond(J_n)', 'cond(J_nC', '4.65', '3.2', '4.7']:
    for m in re.finditer(re.escape(pat), paper):
        a=max(0,m.start()-100); b=min(len(paper),m.end()+160); print('PAPER',pat,repr(paper[a:b]))
print('earlier count', len(re.findall('earlier', paper, re.I)))