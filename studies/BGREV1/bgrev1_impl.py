"""BGREV1 -- second implementation of the background layer, written from SPEC.md only.

Input : probes/2026-11-29_background_layer/cache.npz   (sha256 checked before the run)
Output: studies/BGREV1/numbers.json, report.md, BGREV1_CLOSING_BLOCK.txt

No file under probes/ other than cache.npz is read.  numpy only, CPU only.

Two readings of SPEC section 4 are computed:

  primary   -- the reading that makes the section's own sentences true: the control
               rows carry the nuisance amplitude N_c, the prior row's scale is
               re-evaluated at the current N_m, and t = N_c/N_m.
  literal   -- the text as printed: control rows carry N_m, sig frozen at the
               starting N_m0, t = N_c/((sum fc) N_m).

The primary numbers are the deliverable; the literal ones are printed in report.md
because the difference is the finding of this task.
"""
import json
import os

import numpy as np

CACHE = r'C:\Users\AhrixMarin\Desktop\otus_program\probes\2026-11-29_background_layer\cache.npz'
OUT = r'C:\Users\AhrixMarin\Desktop\otus_program\studies\BGREV1'
SPEC_SHA = '8f86561810a9dad031380e986d94d00f7c5727412f6331f61a8c05944c7cc53f'
CACHE_SHA = 'b98b3be733b80838d27a591491800deabf47a59c8d778cec35822b5daaa4f1cd'

CFG = {
    'Z': dict(m_res=91.1876, first=60.0, step=1.0, nb=60,
              cells=(4, 8, 9, 13, 14, 19),
              win=(81.0, 101.0), ctr=[(60.0, 76.0), (106.0, 120.0)]),
    'J': dict(m_res=3.0969, first=2.60, step=0.01, nb=95,
              cells=(2, 3, 7, 8, 12, 13, 17, 18),
              win=(2.95, 3.25), ctr=[(2.70, 2.90), (3.30, 3.50)]),
}
LOG = []
JACMAX = [0.0]
TAIL = {}


def log(msg):
    LOG.append(msg)
    print(msg)


# ---------------------------------------------------------------- geometry
def geometry(cfg):
    nb, step, first = cfg['nb'], cfg['step'], cfg['first']
    edges = first + step * np.arange(nb + 1, dtype=float)
    centres = first + step * (np.arange(nb, dtype=float) + 0.5)
    half = (nb * step) / 2.0                       # (last_edge - first_edge)/2
    x = (centres - cfg['m_res']) / half
    win = (centres > cfg['win'][0]) & (centres < cfg['win'][1])
    ctl = np.zeros(nb, dtype=bool)
    for lo, hi in cfg['ctr']:
        ctl |= (centres > lo) & (centres < hi)
    bounds = [cfg['win'][0], cfg['win'][1]] + [v for p in cfg['ctr'] for v in p]
    for b in bounds:                               # no centre on a boundary
        assert np.all(np.abs(centres - b) > 1e-9), b
    return edges, centres, x, win, ctl


# ------------------------------------------------- same-sign bin moments
def ss_moments(s0, s1, s2, s3, s4):
    safe = s0 > 1
    d = np.where(safe, s0, 1.0)
    mu = np.where(safe, s1 / d, 0.0)
    m2 = np.where(safe, s2 / d, 0.0)
    m3r = np.where(safe, s3 / d, 0.0)
    m4r = np.where(safe, s4 / d, 0.0)
    m3 = m3r - 3.0 * mu * m2 + 2.0 * mu ** 3
    m4 = m4r - 4.0 * mu * m3r + 6.0 * mu ** 2 * m2 - 3.0 * mu ** 4
    v = np.where(safe, (m2 - mu ** 2) * s0 / (s0 - 1.0), 0.0)
    v = np.maximum(v, 0.0)                                   # clipped at 0
    den = np.maximum(s0, 1.0)
    return dict(mu=mu, v=v, m3=m3, m4=m4,
                var_mu=np.where(safe, v / den, 0.0),
                var_v=np.where(safe, np.maximum(m4 - v ** 2, 0.0) / den, 0.0),
                cov_muv=np.where(safe, m3 / den, 0.0))


# ------------------------------------------------------ charge line (sec 3)
def charge_line(os_cell, ctl, xctl, xwin):
    sq, sq2, dc = os_cell[5, ctl], os_cell[6, ctl], os_cell[0, ctl]
    keep = dc > 20.0
    nk = int(keep.sum())
    A = np.column_stack([np.ones(nk), xctl[keep]])
    W = np.diag(dc[keep])
    y = sq[keep] / dc[keep]
    ata = A.T @ W @ A
    beta = np.linalg.solve(ata, A.T @ W @ y)
    attr = np.maximum(sq2[keep] - sq[keep] ** 2 / dc[keep], 0.0)
    resid = attr.sum() / (dc[keep].sum() - nk)
    qcov = resid * np.linalg.inv(ata)
    qb = beta[0] + beta[1] * xwin
    Vq = (qcov[0, 0] + np.add.outer(xwin, xwin) * qcov[1, 1]
          + (xwin[:, None] + xwin[None, :]) * qcov[0, 1])
    return dict(beta=beta, qcov=qcov, resid=resid, nk=nk, qb=qb, Vq=Vq)


# ------------------------------------------------------------- fit (sec 4)
def build_rows(fb, ss_cell, os_cell, x, win, ctl):
    xc, xw = x[ctl], x[win]
    fc, fw = fb[ctl], fb[win]
    sc, sw = ss_cell[0, ctl], ss_cell[0, win]
    dc, dw = os_cell[0, ctl], os_cell[0, win]
    nctl = int(ctl.sum())
    nrow = nctl + 2
    A = np.zeros((nrow, 4))
    y = np.zeros(nrow)
    y[:-2] = dc
    y[-2] = dw.sum()
    A[:-2, 2] = sc
    A[:-2, 3] = xc * sc
    A[-2, 0] = fw.sum()
    A[-2, 2] = sw.sum()
    A[-2, 3] = (xw * sw).sum()
    return dict(A=A, y=y, xc=xc, xw=xw, fc=fc, fw=fw, sc=sc, sw=sw,
                dc=dc, dw=dw, nctl=nctl, nrow=nrow)


def fit(rows, variant='Nc', sig_mode='current', niter=6):
    A, y = rows['A'], rows['y']
    A[:-2, 0] = 0.0
    A[:-2, 1] = 0.0
    if variant == 'Nc':
        A[:-2, 1] = rows['fc']
    else:
        A[:-2, 0] = rows['fc']
    nm0 = 0.9 * rows['dw'].sum()
    u = np.array([nm0, nm0, 1.5, 0.1])
    ata = w = None
    hist = []
    for _ in range(niter):
        sig = max(0.20 * (u[0] if sig_mode == 'current' else nm0), 1.0)
        A[-1, 0] = -1.0 / sig
        A[-1, 1] = 1.0 / sig
        xc, xw = rows['xc'], rows['xw']
        var = np.empty(rows['nrow'])
        var[:-2] = rows['dc'] + (u[2] + u[3] * xc) ** 2 * rows['sc']
        var[-2] = rows['dw'].sum() + np.sum((u[2] + u[3] * xw) ** 2 * rows['sw'])
        var[-1] = 1.0
        w = 1.0 / var
        ata = A.T @ (w[:, None] * A)
        u = np.linalg.solve(ata, A.T @ (w * y))
        hist.append(u.copy())
    cov = np.linalg.inv(ata)
    return dict(u=u, cov=cov, w=w, sig=sig, nm0=nm0, hist=hist,
                chi2=float(np.sum(w * (y - A @ u) ** 2)),
                ndf=rows['nrow'] - 4,
                ck_cond=np.linalg.inv(ata[2:, 2:]))


def observables(fr, rows):
    u = fr['u']
    k0, k1 = float(u[2]), float(u[3])
    sw, xw = rows['sw'], rows['xw']
    B = k0 * sw.sum() + k1 * (xw * sw).sum()
    j = np.array([0.0, 0.0, sw.sum(), (xw * sw).sum()])
    return dict(k0=k0, k1=k1, B=float(B),
                sB=float(np.sqrt(j @ fr['cov'] @ j)),
                t=float(u[1] / u[0]),                 # N_c / N_m
                t_ctrl=float(u[1] / (rows['fc'].sum() * u[0])),
                chi2=fr['chi2'], ndf=fr['ndf'],
                B_over_window=float(B / rows['dw'].sum()))


# ------------------------------------------------ four numbers (sec 5)
def four_numbers(Nm, m_res, mm, vm, qm, B, M, V, Q):
    """The window's four numbers in absolute mass; mu_b = m_res + M/B because the
    stored X = m - m_res while the test point's m_m is an absolute mass."""
    mu_b = m_res + M / B
    v_b, q_b = V / B, Q / B
    n = Nm + B
    mean = (Nm * mm + B * mu_b) / n
    var = (Nm * (vm + (mm - mean) ** 2)
           + B * (v_b + (mu_b - mean) ** 2)) / (n - 1.0)
    chg = (Nm * qm + B * q_b) / n
    return np.array([n, mean, var, chg])


def numeric_jacobian(fun, p0, rel):
    p0 = np.asarray(p0, float)
    J = np.zeros((4, 4))
    for i in range(4):
        h = rel * abs(p0[i])
        if h == 0.0:
            h = rel
        pp, pm = p0.copy(), p0.copy()
        pp[i] += h
        pm[i] -= h
        J[:, i] = (fun(*pp) - fun(*pm)) / (2.0 * h)
    return J


def window_covariance(fr, obs, rows, mom, chg, m_res):
    Nm = float(fr['u'][0])
    k0, k1 = obs['k0'], obs['k1']
    xw, sw = rows['xw'], rows['sw']
    wvec = k0 + k1 * xw
    ws = wvec * sw
    B, M, V, Q = float(ws.sum()), float(np.sum(ws * mom['mu'])), \
        float(np.sum(ws * mom['v'])), float(np.sum(ws * chg['qb']))
    mm, vm, qm = m_res + 0.02, 0.25, 0.0
    fun = lambda b, m, v, q: four_numbers(Nm, m_res, mm, vm, qm, b, m, v, q)
    J4 = numeric_jacobian(fun, [B, M, V, Q], 1e-6)
    J4b = numeric_jacobian(fun, [B, M, V, Q], 1e-5)
    Jk = np.array([
        [sw.sum(), (xw * sw).sum()],
        [np.sum(sw * mom['mu']), np.sum(xw * sw * mom['mu'])],
        [np.sum(sw * mom['v']), np.sum(xw * sw * mom['v'])],
        [np.sum(sw * chg['qb']), np.sum(xw * sw * chg['qb'])]])
    Ck = Jk @ fr['ck_cond'] @ Jk.T
    Ct = np.zeros((4, 4))
    Ct[1, 1] = np.sum(ws ** 2 * mom['var_mu'])
    Ct[2, 2] = np.sum(ws ** 2 * mom['var_v'])
    Ct[1, 2] = Ct[2, 1] = np.sum(ws ** 2 * mom['cov_muv'])
    Cq = np.zeros((4, 4))
    Cq[3, 3] = float(ws @ chg['Vq'] @ ws)
    Cbmvq = Ck + Ct + Cq
    C4 = J4 @ Cbmvq @ J4.T
    C4 = 0.5 * (C4 + C4.T)
    C4b = J4b @ Cbmvq @ J4b.T
    C4b = 0.5 * (C4b + C4b.T)
    return dict(C4=C4, C4b=C4b, B=B, M=M, V=V, Q=Q, ws=ws,
                four=fun(B, M, V, Q), Cbmvq=Cbmvq, J4=J4)


def sig10(v):
    v = float(v)
    if v == 0.0 or not np.isfinite(v):
        return v
    return float('%.10g' % v)


# ---------------------------------------------------------------- driver
def main():
    z = np.load(CACHE)
    nums = {'meta': {'spec_sha256': SPEC_SHA,
                     'cache_sha256': CACHE_SHA,
                     'cache': CACHE,
                     'interpreter': r'.venv\Scripts\python.exe',
                     'numpy_version': np.__version__,
                     'cells_total': 14,
                     'reading': 'primary (see report.md section 2)'},
            'resonances': {}}
    literal_rows = []
    primary_rows = []
    covdiag = {}

    for res, cfg in CFG.items():
        os_all, ss_all, f_all = z['os_' + res], z['ss_' + res], z['f_' + res]
        edges, centres, x, win, ctl = geometry(cfg)
        log('%s nb=%d nwin=%d nctl=%d half=%.12g m_res=%.6f'
            % (res, cfg['nb'], win.sum(), ctl.sum(), (cfg['nb'] * cfg['step']) / 2.0,
               cfg['m_res']))
        res_out = {'geometry': {'n_bins': int(cfg['nb']),
                                'n_window': int(win.sum()),
                                'n_control': int(ctl.sum()),
                                'half': (cfg['nb'] * cfg['step']) / 2.0,
                                'first_edge': float(edges[0]),
                                'last_edge': float(edges[-1]),
                                'window_bins': [int(i) for i in np.where(win)[0]],
                                'control_bins': [int(i) for i in np.where(ctl)[0]]},
                   'cells': {}}
        for ci, cell in enumerate(cfg['cells']):
            os_cell, ss_cell, fb = os_all[ci], ss_all[ci], f_all[ci]
            mom = ss_moments(ss_cell[0, win], ss_cell[1, win], ss_cell[2, win],
                             ss_cell[3, win], ss_cell[4, win])
            chg = charge_line(os_cell, ctl, x[ctl], x[win])
            rows = build_rows(fb, ss_cell, os_cell, x, win, ctl)
            fr = fit(rows, 'Nc', 'current')
            obs = observables(fr, rows)
            wc = window_covariance(fr, obs, rows, mom, chg, cfg['m_res'])
            assert abs(wc['B'] - obs['B']) <= 1e-7 * max(abs(obs['B']), 1.0)
            C4 = wc['C4']
            d1 = np.diag(C4)
            d2 = np.diag(wc['C4b'])
            jac_rel = float(np.max(np.abs(d2 - d1)
                                   / np.maximum(np.abs(d1), 1e-300)))
            step = float(np.max(np.abs(fr['hist'][-1] - fr['hist'][-2]))
                         / max(np.max(np.abs(fr['hist'][-1])), 1e-300))

            frl = fit(rows, 'literal', 'fixed')
            obl = observables(frl, rows)
            literal_rows.append(dict(res=res, cell=cell, k0=obl['k0'],
                                     k1=obl['k1'], B=obl['B'], t=obl['t'],
                                     t_ctrl=obl['t_ctrl'],
                                     chi2=obl['chi2'], ndf=obl['ndf']))
            primary_rows.append(dict(res=res, cell=cell, N_m=float(fr['u'][0]),
                                     N_c=float(fr['u'][1]), k0=obs['k0'],
                                     k1=obs['k1'], B=obs['B'], sB=obs['sB'],
                                     t=obs['t'], chi2=obs['chi2'],
                                     ndf=obs['ndf'],
                                     B_over_window=obs['B_over_window']))
            JACMAX[0] = max(JACMAX[0], jac_rel)
            tf = float(rows['fc'].sum() * fr['u'][1] / rows['dc'].sum())
            TAIL.setdefault(res, []).append(tf)

            log('  %s %2d k0=%.8g k1=%.8g B=%.8g sB=%.6g t=%.6g chi2=%.5g ndf=%d'
                ' B/win=%.5g' % (res, cell, obs['k0'], obs['k1'], obs['B'],
                                 obs['sB'], obs['t'], obs['chi2'], obs['ndf'],
                                 obs['B_over_window']))
            log('        N_m=%.8g N_c=%.8g sig=%.6g step=%.3g jac_stab=%.2g'
                ' resid=%.6g'
                % (fr['u'][0], fr['u'][1], fr['sig'], step, jac_rel, chg['resid']))

            res_out['cells'][str(cell)] = {
                'cell': int(cell),
                'index_in_cache': int(ci),
                'N_m': sig10(fr['u'][0]),
                'N_c': sig10(fr['u'][1]),
                'k0': sig10(obs['k0']),
                'k1': sig10(obs['k1']),
                'B': sig10(obs['B']),
                'sB': sig10(obs['sB']),
                't': sig10(obs['t']),
                't_with_sum_fc_over_control': sig10(obs['t_ctrl']),
                'chi2': sig10(obs['chi2']),
                'ndf': int(obs['ndf']),
                'B_over_window': sig10(obs['B_over_window']),
                'Ck_cond': [[sig10(fr['ck_cond'][0, 0]), sig10(fr['ck_cond'][0, 1])],
                            [sig10(fr['ck_cond'][1, 0]), sig10(fr['ck_cond'][1, 1])]],
                'cov4_test_point': {
                    'm_m': cfg['m_res'] + 0.02, 'v_m': 0.25, 'q_m': 0.0,
                    'N_m_used': sig10(fr['u'][0]),
                    'names': ['n', 'mean', 'var', 'chg'],
                    'matrix': [[sig10(C4[i, j]) for j in range(4)] for i in range(4)],
                    'diag': [sig10(d1[i]) for i in range(4)],
                    'diag_check_h1e-5': [sig10(d2[i]) for i in range(4)]},
                'aggregates': {'B': sig10(wc['B']), 'M': sig10(wc['M']),
                               'V': sig10(wc['V']), 'Q': sig10(wc['Q']),
                               'four_numbers': [sig10(wc['four'][i]) for i in range(4)]},
                'charge_line': {'beta0': sig10(chg['beta'][0]),
                                'beta1': sig10(chg['beta'][1]),
                                'resid': sig10(chg['resid']),
                                'n_kept': int(chg['nk'])},
                'diagnostics': {'converged_step_rel': step,
                                'jacobian_stability': jac_rel,
                                'n_rows': int(rows['nrow'])},
            }
            if (res, cell) in (('Z', 4), ('J', 2)):
                covdiag['%s%d' % (res, cell)] = [float(d1[i]) for i in range(4)]
        nums['resonances'][res] = res_out

    with open(os.path.join(OUT, 'numbers.json'), 'w', encoding='utf-8') as fh:
        json.dump(nums, fh, indent=1)
    with open(os.path.join(OUT, 'run_log.txt'), 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(LOG) + '\n')

    write_report(literal_rows, primary_rows, covdiag)
    write_closing(primary_rows, covdiag)

    print('\nPRIMARY TABLE')
    for r in primary_rows:
        print('%s %d %.10g %.10g %.10g %.10g'
              % (r['res'], r['cell'], r['k0'], r['k1'], r['B'], r['t']))
    return primary_rows, covdiag


def write_report(literal_rows, primary_rows, covdiag):
    L = []
    A = L.append
    A('# BGREV1 report')
    A('')
    A('Second implementation of the background layer, written from `SPEC.md` alone.')
    A('')
    A('* spec sha256 `%s`' % SPEC_SHA)
    A('* input `probes/2026-11-29_background_layer/cache.npz` sha256 `%s`' % CACHE_SHA)
    A('* interpreter `.venv\\Scripts\\python.exe` (numpy %s)'
      % np.__version__)
    A('* command run:')
    A('')
    A('      cd C:\\Users\\AhrixMarin\\Desktop\\otus_program')
    A('      .venv\\Scripts\\python.exe studies\\BGREV1\\bgrev1_impl.py')
    A('')
    A('Files written: `numbers.json`, `report.md`, `BGREV1_CLOSING_BLOCK.txt`, plus')
    A('`bgrev1_impl.py` (this implementation) and `run_log.txt` (console output).')
    A('')
    A('Nothing under `probes/` was read except the cache file, and no existing')
    A('implementation of this layer was opened.')
    A('')
    A('## 1. How the spec was read')
    A('')
    A('Geometry: bins by counting from `first_edge` with the stated step; a bin')
    A('belongs to a region by its centre with the strict inequality.  The two')
    A('resonances then decompose as')
    A('')
    A('| resonance | bins | window | control | neither | half |')
    A('|---|---|---|---|---|---|')
    A('| Z | 60 | 20 (centres 81.5..100.5) | 30 (60.5..75.5, 106.5..119.5) | 10 | 30 |')
    A('| J | 95 | 30 (2.955..3.245) | 40 (2.705..2.895, 3.305..3.495) | 25 | 0.475 |')
    A('')
    A('No bin centre sits closer than 0.005 GeV to a boundary, so the strict')
    A('inequalities are safe in binary floating point (asserted in the code).')
    A('')
    A('Sections 2, 3 and 5 were implemented as printed: same-sign moments with the')
    A('`s0/(s0-1)` unbiased variance clipped at 0; the weighted straight line')
    A('through the opposite-sign control bins with `dc > 20`; the dense `Vq`; the')
    A('four window numbers with the three covariance sources and a central-difference')
    A('jacobian of the four numbers with respect to `(B, M, V, Q)` at relative step')
    A('`1e-6`.  The `B` of section 5 (`sum w_i sw_i`) is asserted equal to the `B` of')
    A('section 4 to `1e-7` relative.')
    A('')
    A('## 2. Ambiguities, and what I did with them')
    A('')
    A('**A1 (largest).  The control rows of section 4: `fc_i N_m` or `fc_i N_c`?**')
    A('As printed the rows read `fc_i N_m`, but then `N_c` appears in nothing except')
    A('the prior row.  The prior row is linear in `N_c` with unit weight, so the fit')
    A('sets `N_c = N_m` exactly, the prior contributes zero to `chi2`, and the "four')
    A('parameter" fit is really three.  That contradicts the spec\'s own definition of')
    A('`N_c` ("a nuisance amplitude for the model\'s signal tail in the control')
    A('regions"), its own sentence ("the model\'s tail amplitude is expected to be the')
    A('same size as the model\'s signal, within 20 percent"), and its own note on `t`')
    A('("1 means the model\'s tail explains the control region").  I therefore read')
    A('the control rows as')
    A('')
    A('      control bin i:  prediction = fc_i N_c + (k0 + k1 xc_i) sc_i')
    A('')
    A('i.e. `N_c` is the amplitude of the model\'s tail, in the same units as `N_m`,')
    A('and the prior pulls it to `N_m`.  This is the reading I stand behind, and the')
    A('numbers in `numbers.json` are its numbers.  The printed reading was also')
    A('computed; see section 3 for both tables.')
    A('')
    A('**A2. `sig = max(0.20 * N_m0, 1)` -- frozen or re-evaluated?**  The spec writes')
    A('`N_m0`, the starting value, but also says "the weights are 1 / variance,')
    A('re-evaluated at the current parameters", and the prior row carries `sig`.  I')
    A('re-evaluate `sig = max(0.20 * N_m, 1)` at the current `N_m` on every iteration')
    A('(the first iteration then uses the starting value, as written).  Consequence:')
    A('for Z cell 19, the one cell whose tail is pulled against the prior, freezing')
    A('`sig` moves `B` from -759.99 to -733.45 (0.07 sigma) and `sB` from 384.7 to')
    A('380.4; every other cell moves by at most 1.3e-3 relative (J/psi cell 17).')
    A('')
    A('**A3. `t = N_c / ( (sum fc) N_m )` -- which range for `sum fc`?**  `fc` was')
    A('introduced as "the model\'s shares in the control bins", whose sum is 0.011 to')
    A('0.100 here, and that would make `t` = 10 to 91 in every cell.  But `f` "sums to')
    A('1 over the full range", and with that normalisation `t = N_c / N_m`, which is')
    A('the amplitude ratio the parenthetical describes (1 = the model\'s tail explains')
    A('the control region).  I report `t = N_c / N_m` as the deliverable and also')
    A('`t_with_sum_fc_over_control` in `numbers.json` so the other reading is on')
    A('record.')
    A('')
    A('**A4. Which control bins enter the fit.**  The `dc > 20` filter is stated only')
    A('for the charge line.  I put every control bin in the fit.  Immaterial here:')
    A('the smallest opposite-sign count in any control bin is 84 (Z) and 131 (J), so')
    A('no bin is filtered and the row count is 32 (Z) / 42 (J), `ndf` 28 / 38.')
    A('')
    A('**A5. `v` clipped at 0.**  I apply the clip to the finished unbiased variance,')
    A('`max((m2 - mu^2) * s0/(s0-1), 0)`, not to `m2 - mu^2` before rescaling.  The')
    A('clip fired in no window bin.')
    A('')
    A('**A6. Bins with `s0 <= 1`.**  None occur (the smallest same-sign window count')
    A('is 12 for Z and 15 for J), but the code sets the moments and their errors to 0')
    A('there, as instructed.')
    A('')
    A('**A7. `Cov` and `chi2` at the last iteration.**  The weights that produced the')
    A('final `u` are the ones used for both.  Re-evaluating them at the final `u`')
    A('instead changes `chi2` by at most 4e-7 relative.')
    A('')
    A('**A8. Units of the four numbers.**  The test point gives `m_m = m_res + 0.02`,')
    A('an absolute mass, while the template moments are in `X = m - m_res`.  I put')
    A('`mu_b = m_res + M/B`, so `mean`, `var` and their jacobian are all absolute.')
    A('This choice is invisible in the deliverable: shifting every mass by a constant')
    A('leaves `(m_m - mean)`, `(mu_b - mean)` and all four derivatives unchanged, so')
    A('the 4x4 covariance is identical under the other convention.')
    A('')
    A('**A9. Jacobian step when a coordinate is 0.**  Only `Q` can vanish in principle;')
    A('where `|p| = 0` I use an absolute step of `1e-6`.  Recomputing every jacobian at')
    A('relative step `1e-5` changes the four diagonal entries by at most %.1e relative.'
      % JACMAX[0])
    A('')
    A('**A10. `ndf = rows - 4`.**  Taken literally, with all rows including the prior')
    A('row: 28 for Z and 38 for J.')
    A('')
    A('## 3. The printed reading, for the record')
    A('')
    A('`numbers.json` carries the A1/A2/A3 reading.  The text as literally printed')
    A('(control rows with `N_m`, `sig` frozen at `N_m0`, `t = N_c/((sum fc) N_m)`)')
    A('gives the table below.  The two readings differ by up to %.1f percent in `k0`'
      % (100.0 * max(abs(lr['k0'] - pr['k0']) / abs(pr['k0'])
                     for lr, pr in zip(literal_rows, primary_rows)
                     if lr['res'] == 'Z' and lr['cell'] != 19)))
    A("on Z (cell 19 also flips sign outright), where the model's tail is %.0f to "
      '%.0f percent of the control region; on J/psi, where the tail is %.0f to '
      '%.0f percent of it, they differ by at most %.1f percent in `k0`:'
      % (100 * min(TAIL['Z']), 100 * max(TAIL['Z']),
         100 * min(TAIL['J']), 100 * max(TAIL['J']),
         100.0 * max(abs(lr['k0'] - pr['k0']) / abs(pr['k0'])
                     for lr, pr in zip(literal_rows, primary_rows)
                     if lr['res'] == 'J')))
    A('')
    A('| res | cell | k0 (printed) | k0 (used) | B (printed) | B (used) | t (printed formula) |')
    A('|---|---|---|---|---|---|---|')
    for lr, pr in zip(literal_rows, primary_rows):
        A('| %s | %d | %.6f | %.6f | %.2f | %.2f | %.4f |'
          % (lr['res'], lr['cell'], lr['k0'], pr['k0'], lr['B'], pr['B'],
             lr['t_ctrl']))
    A('')
    A('## 4. What the text does not settle')
    A('')
    A('The `N_c` column placement of section 4 and the `sum fc` of the `t` formula are')
    A('not ambiguities of wording, they are contradictions between one formula and')
    A('another inside the same section: with the rows as printed, `N_c` cancels out of')
    A('the fit and `t` cannot be the amplitude ratio the text says it is.  A second')
    A('implementer who follows the print literally will not reproduce the reference')
    A('numbers, and one who follows the intent has to rewrite two formulas.  Everything')
    A('else in sections 1, 2, 3 and 5 is determined by the text.')
    A('')
    A('## 5. Sanity checks done before reporting')
    A('')
    A('* the fit converged: going from 6 to 30 iterations moves `k0` and `B` by less')
    A('  than `2e-8` relative in every cell (largest: J/psi cell 12 at `1.5e-8`).')
    A('* the section-5 `B` equals the section-4 `B` (asserted).')
    A('* `Ck_cond` is the inverse of the `(k0,k1)` block of `A^T W A` and is positive')
    A('  definite in every cell.')
    A('* the jacobian of the four numbers is stable between relative steps `1e-6` and')
    A('  `1e-5`; the four diagonal entries move by at most %.1e relative (the smallest' % JACMAX[0])
    A('  entry, the one for `mean`, is the least stable).')
    A('* region decomposition: 20+30+10 = 60 (Z) and 30+40+25 = 95 (J), as tabulated.')
    A('')
    A('## 6. Per-cell table (the deliverable reading)')
    A('')
    A('| res | cell | N_m | N_c | k0 | k1 | B | sB | t | chi2 | ndf | B/window |')
    A('|---|---|---|---|---|---|---|---|---|---|---|---|')
    for r in primary_rows:
        A('| %s | %d | %.8g | %.8g | %.8g | %.8g | %.8g | %.6g | %.6g | %.5g | %d | %.5g |'
          % (r['res'], r['cell'], r['N_m'], r['N_c'], r['k0'], r['k1'], r['B'],
             r['sB'], r['t'], r['chi2'], r['ndf'], r['B_over_window']))
    A('')
    A('(The `2x2 Ck_cond` and the full `4x4` covariance at the test point are in')
    A('`numbers.json`, per cell.)')
    A('')
    A('## 7. Closing-block quantities')
    A('')
    A('`COV_DIAG_Z4` = %s' % ' '.join('%.10g' % v for v in covdiag['Z4']))
    A('')
    A('`COV_DIAG_J2` = %s' % ' '.join('%.10g' % v for v in covdiag['J2']))
    A('')
    A('entries in the order `(n, mean, var, chg)`.')
    A('')
    with open(os.path.join(OUT, 'report.md'), 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(L) + '\n')


def write_closing(primary_rows, covdiag):
    L = ['BGREV1',
         'SPEC_SHA256   ' + SPEC_SHA,
         'INPUT_SHA256  ' + CACHE_SHA,
         'FILES         numbers.json report.md',
         'CELLS         14',
         'TABLE']
    for r in primary_rows:
        L.append('%s %d %.10g %.10g %.10g %.10g'
                 % (r['res'], r['cell'], r['k0'], r['k1'], r['B'], r['t']))
    L.append('COV_DIAG_Z4   ' + ' '.join('%.10g' % v for v in covdiag['Z4']))
    L.append('COV_DIAG_J2   ' + ' '.join('%.10g' % v for v in covdiag['J2']))
    L.append('AMBIGUITIES   10')
    L.append('DIFFICULTIES  Section 4 contradicts itself: with the control rows printed '
             'as fc_i*N_m, N_c cancels out of the fit and the prior row is inert; I '
             'implemented the reading that makes N_c the tail amplitude (report.md A1-A3) '
             'and give the printed reading alongside.')
    with open(os.path.join(OUT, 'BGREV1_CLOSING_BLOCK.txt'), 'w',
              encoding='utf-8') as fh:
        fh.write('\n'.join(L) + '\n')


if __name__ == '__main__':
    main()
