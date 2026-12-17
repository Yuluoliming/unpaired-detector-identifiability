import json, collections
d = json.load(open(r'C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify\T8a\U4_old_repro.json'))
lp = d['legacy_problem_list']
print('keys:', list(lp.keys()))
print('cells keys:', list(d['cells'].keys()))
print('z cells n:', len(d['cells']['z']))
for it in d['cells']['z']:
    print(it['ieta'], it['ipt'], 'conv', it['converged'], 'usable', it['usable'], 'mu %.4f sig %.4f gam %.3f chi2/ndf %.2f n %.0f' % (it['mu'], it['sigma'], it['gamma'], it['chi2_ndf'], it['n_window']))
