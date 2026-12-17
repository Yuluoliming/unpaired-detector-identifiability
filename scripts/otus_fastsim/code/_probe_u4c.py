import json, collections
d = json.load(open(r'C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify\T8a\U4_old_repro.json'))
lp = d['legacy_problem_list']
for reg in lp:
    items = lp[reg]
    c = collections.Counter(t for it in items for t in it['tags'])
    print(reg, 'flagged', len(items), 'of', len(d['cells'][reg]), 'tags', dict(c))
    for it in items:
        if 'chi2_ndf>5' in it['tags'] or 'not_converged' in it['tags'] or 'gamma_at_lower_bound' in it['tags']:
            print('   ', it['cell'], it['tags'], 'chi2/ndf=%.3f' % it['chi2_ndf'], 'mu=%.4f' % it['mu'], 'gam=%.3f' % it['gamma'], 'n=%.0f' % it['n_window'])
