import re
p='C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/paired_bootstrap_delivered.py'
s=open(p,encoding='utf-8').read()
s=s.replace('''def summarize(values):
    rng = np.random.default_rng(SEED)
    n = values.size
    boots = np.array([rng.choice(values, size=n, replace=True).mean() for _ in range(NB)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {
        "sample_mean": float(values.mean()),
        "bootstrap_median": float(np.median(boots)),
        "ci95": [float(lo), float(hi)],
        "fraction_network_better": float(np.mean(boots < 0)),
    }''','''def summarize(values, higher_is_better):
    rng = np.random.default_rng(SEED)
    n = values.size
    boots = np.array([rng.choice(values, size=n, replace=True).mean() for _ in range(NB)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    better = boots > 0 if higher_is_better else boots < 0
    return {
        "sample_mean": float(values.mean()),
        "bootstrap_median": float(np.median(boots)),
        "ci95": [float(lo), float(hi)],
        "fraction_network_better": float(np.mean(better)),
    }''')
s=s.replace('"delta_pass": summarize(dpass),','"delta_pass": summarize(dpass, higher_is_better=True),')
s=s.replace('"delta_mean_log_sq": summarize(dmsle),','"delta_mean_log_sq": summarize(dmsle, higher_is_better=False),')
open(p,'w',encoding='utf-8').write(s)
print('patched')
