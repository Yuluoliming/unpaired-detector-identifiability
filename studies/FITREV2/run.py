import numpy as np, time, json
from fitrev import *
t0 = time.time()
st, d, cells = load(); prior = np.asarray(d['prior'], float)
x0 = np.asarray(d['x0'], float); xt = np.asarray(d['x_test'], float)
rN = make_resid(st, d, cells, 'P2', 'N')
A = dict(r_x0=rN(x0), r_xt=rN(xt), J_x0=jac(rN, x0, prior)); logs = {}
for cfg in ['P2', 'P1']:
    for tag, tol in [('adopted', 1e-2), ('tight', 1e-4)]:
        o = two_pass(st, d, cells, cfg, tol, x0)
        for k in ['x1', 'x2', 'chi2', 'iters', 'sd', 'r2', 'sigma', 'cov_theta']:
            A['%s_%s_%s' % (cfg, tag, k)] = np.asarray(o[k], float)
        logs[cfg + '_' + tag] = dict(chi2=o['chi2'].tolist(), iters=o['iters'].tolist(), moves=[[float(v) for v in m] for m in o['moves']])
        print(cfg, tag, o['chi2'], o['iters'], flush=True)
        if tag == 'tight':
            print('  theta table:')
            for i, nme in enumerate(st['names']):
                print('   %-9s %+.6e  sigma %.4e  sigma/prior %.4f' % (nme, o['x2'][i], o['sigma'][i], o['sigma'][i] / prior[i]))
np.savez('answers.npz', **A)
json.dump(logs, open('run_log.json', 'w'), indent=1)
print('ARRAYS', len(A), 'FINITE', sum(np.all(np.isfinite(v)) for v in A.values()), 'TIME', time.time() - t0)
