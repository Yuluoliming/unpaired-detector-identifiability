import os, sys, json, time, platform
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '-1')
import numpy as np
import scipy
import scipy.sparse as sp
import scipy.linalg as sla
from fglib import *
from fgmain import Run, BLKS

mode = sys.argv[1]
OUTROOT = r'C:\Users\AhrixMarin\Desktop\otus_program\studies\FGREV2'
if mode == 'smoke':
    INB = r'D:\otus_program_data\fgrev1_kit\smoke\inputs'
    OUT = os.path.join(OUTROOT, 'smoke')
else:
    INB = r'D:\otus_program_data\fgrev1_kit\inputs'
    OUT = OUTROOT
os.makedirs(os.path.join(OUT, 'cache'), exist_ok=True)
LOG = open(os.path.join(OUT, 'run_%s.log' % mode), 'a', buffering=1)


def log(*a):
    s = ' '.join(str(x) for x in a)
    LOG.write(time.strftime('%H:%M:%S ') + s + '\n')


def J_(name, obj):
    json.dump(obj, open(os.path.join(OUT, name), 'w'), indent=1)


def done(name):
    return os.path.exists(os.path.join(OUT, name))


def main():
    T00 = time.time()
    R = Run(INB, OUT)
    steps = {}
    selfchk = {}

    def step(name):
        class C:
            def __enter__(s):
                s.t = time.time(); log('--- start', name)
            def __exit__(s, *e):
                steps[name] = dict(seconds=time.time() - s.t, main_peak_mb=peak_mb(), worker_peak_mb=R.peaks['workers'])
                log('--- done', name, '%.1fs' % steps[name]['seconds'])
        return C()

    # ---------------------------------------------------------- rows, pass 1 and pass 2
    cpath = os.path.join(OUT, 'cache', 'rows.npz')
    with step('rows'):
        if os.path.exists(cpath):
            z = np.load(cpath)
            for b in BLKS:
                R.rows1[b] = z[b + '_bin_pass1']; R.rows2[b] = z[b + '_bin_pass2']
        else:
            for b in BLKS:
                R.rows1[b] = R.compute_rows(b, ('none',))
                R.rows2[b] = R.compute_rows(b, ('x', R.x_pass1))
            np.savez(cpath, **{b + '_bin_pass1': R.rows1[b] for b in BLKS}, **{b + '_bin_pass2': R.rows2[b] for b in BLKS})
    log('rows differing pass1/pass2:', {b: int((R.rows1[b] != R.rows2[b]).sum()) for b in BLKS})
    # ---------------------------------------------------------- setup pass 2
    with step('setup'):
        for b in BLKS:
            R.setup_block(b, R.rows2[b])
    for b in BLKS:
        B = R.B[b]
        log(b, 'nrow', B['nrow'], 'G', B['G'], 'used', int(B['ok'].sum()))

    # ---------------------------------------------------------- A: forward
    with step('forward'):
        x0 = np.zeros(NU)
        Fz, pz, prz, msz = R.F(x0, detail=True)
        Fs, ps, prs, mss = R.F(R.x_stored, detail=True)
        log('F zero', Fz, 'F stored', Fs)
        J_('out_forward.json', {'chi2_parts_zero': pz, 'prior_zero': prz, 'chi2_parts_stored': ps,
                                'prior_stored': prs, 'F_zero': Fz, 'F_stored': Fs,
                                'rows': [dict(phi_rows=R.B[b]['nrow'], groups=R.B[b]['G'],
                                              group_rows_used=int(R.B[b]['ok'].sum())) for b in BLKS]})
        # B arrays
        arrs = {}
        sums_s = {b: R.stats(b, ('x', R.x_stored)) for b in BLKS}
        sums_z = {b: R.stats(b, ('x', x0)) for b in BLKS}
        for ib, b in enumerate(BLKS):
            B = R.B[b]
            for k in ['bins', 'gkey', 'fg', 'var_m_ref', 'y_r', 'w_r', 'y_mu', 'w_mu', 'y_v', 'w_v', 'ok',
                      'glo', 'ghi', 'gtau', 'cH', 'cL', 'd_os', 'neff_layer']:
                arrs[b + '_' + k] = B[k]
            arrs[b + '_group_of_row'] = B['gor']; arrs[b + '_dil_r'] = B['dil']; arrs[b + '_S0_data'] = B['S0_data']
            if b == 'Z':
                arrs['Z_d_ss'] = B['d_ss']
            else:
                arrs['J_d_band'] = B['d_band']
            mz = msz[ib]; ms = mss[ib]
            arrs[b + '_mean_zero'] = mz['mean'] * B['dil']; arrs[b + '_mu_zero'] = mz['mu']; arrs[b + '_v_zero'] = mz['v']
            arrs[b + '_mean_stored'] = ms['mean'] * B['dil']; arrs[b + '_mu_stored'] = ms['mu']; arrs[b + '_v_stored'] = ms['v']
            arrs[b + '_S0_stored'] = ms['S0']; arrs[b + '_neff_stored'] = ms['neff']
            arrs[b + '_Gs_stored'] = ms['Gs']; arrs[b + '_Bn_stored'] = ms['Bn']
            arrs[b + '_bin_pass1'] = R.rows1[b]; arrs[b + '_bin_pass2'] = R.rows2[b]
        np.savez(os.path.join(OUT, 'out_arrays.npz'), **arrs)

    # ---------------------------------------------------------- self checks S1, S2, S3, S4, S10
    with step('selfchecks_1'):
        # S1
        s1 = {}
        zx = ('x', np.zeros(NU))
        for b in BLKS:
            rz = R.compute_rows(b, zx)
            s1[b + '_rows_nox_vs_x0_differ'] = int((rz != R.rows1[b]).sum())
            a = getslice(INB, b, 0, min(300000, R.N[b]))
            m1 = chain(a, ('none',))['m']; m2 = chain(a, zx)['m']
            s1[b + '_mass_maxabsdiff'] = float(np.max(np.abs(m1 - m2)))
            sa = R.stats(b, ('none',)); sb = R.stats(b, zx)
            mx = 0.0
            for k in ['s0', 's1', 'R2', 'R3', 'R4', 'Gs', 'Bn']:
                den = np.maximum(np.abs(sa[k]), 1e-300)
                mx = max(mx, float(np.max(np.abs(sa[k] - sb[k]) / np.maximum(np.abs(sa[k]), 1e-12 * np.max(np.abs(sa[k]))+1e-300))))
            s1[b + '_stats_maxreldiff'] = mx
        selfchk['S1'] = s1
        # S2: independent direct sums in the main process
        s2 = {}
        for b in BLKS:
            B = R.B[b]; T = B['T']
            tot_row = 0.0; tot_grp = 0.0
            for a0 in range(0, R.N[b], 200000):
                e0 = min(R.N[b], a0 + 200000)
                A = getslice(INB, b, a0, e0)
                r = R.rows2[b][a0:e0].astype(np.int64)
                sel = T['rowpos'][r] >= 0
                A = subset(A, sel)
                g = T['rowg'][r[sel]]
                m = chain(A, ('none',))['m']
                soft, _ = soft_fn(m, T['lo'], T['hi'], T['tau'])
                tot_row += float(np.sum(A['w'] * soft))
                sg, _ = soft_fn(m, T['glo'][g], T['ghi'][g], T['gtau'][g])
                tot_grp += float(np.sum(A['w'] * sg))
            sa = R.stats(b, ('none',))
            s2[b] = dict(sum_s0_rows=float(sa['s0'].sum()), direct_rows=tot_row,
                         sum_Gs0=float(sa['Gs'][0].sum()), direct_groups=tot_grp,
                         rel_rows=abs(sa['s0'].sum() - tot_row) / tot_row, rel_groups=abs(sa['Gs'][0].sum() - tot_grp) / tot_grp)
        selfchk['S2'] = s2
        # S3, S4, S10
        s3 = {}; s4 = {}; s10 = {}
        for ib, b in enumerate(BLKS):
            B = R.B[b]
            s = sums_s[b]
            p, ms, e, rwu = R.chi2_parts(B, s)
            sw = np.bincount(B['gor'], np.sqrt(B['w_r']) * (np.sqrt(B['w_r']) * rwu) / np.sqrt(B['w_r']), B['G'])  # sum of w*rwu... (whitened / sqrt(w)) * w
            # statement: w_r-weighted sum of whitened residual (divided by sqrt(w_r)) -> sum w * rwu
            sw = np.bincount(B['gor'], B['w_r'] * rwu, B['G'])
            ref = np.bincount(B['gor'], B['w_r'] * np.abs(rwu), B['G'])
            s3[b] = dict(max_abs=float(np.max(np.abs(sw))), max_rel_to_sum_abs=float(np.nanmax(np.abs(sw) / np.where(ref > 0, ref, np.nan))))
            cnt = np.bincount(R.rows2[b].astype(np.int64), minlength=NBIN)
            s4[b] = dict(valid_rows_with_pairs_min=int(cnt[B['bins']].min()),
                         every_group_has_row=bool(np.all(np.bincount(B['gor'], minlength=B['G']) > 0)),
                         gkey_increasing=bool(np.all(np.diff(B['gkey']) > 0)))
            sm = R.stats(b, ('x', np.zeros(NU)))
            s10[b] = dict(sum_s0d=float(B['s0d'][B['bins']].sum()), sum_model_s0=float(sm['s0'].sum()),
                          ratio=float(B['s0d'][B['bins']].sum() / sm['s0'].sum()))
        selfchk['S3'] = s3; selfchk['S4'] = s4; selfchk['S10'] = s10

    # ---------------------------------------------------------- S5 prior
    with step('selfcheck_S5'):
        from prior_rebuild import rebuild
        Pr = rebuild()
        P = R.P
        parts = sum(sp.coo_matrix((R.pz[k + '_v'], (R.pz[k + '_i'], R.pz[k + '_j'])), shape=(NU, NU)).tocsr()
                    for k in ['bin_averages_EO', 'smoothness_EO', 'levels_and_steps_KL', 'wide_scale_change_E'])
        asym = abs(P - P.T).max()
        s5 = dict(symmetry_max_abs=float(asym), parts_minus_total_max_abs=float(abs(parts - P).max()),
                  rebuilt_minus_total_max_abs=float(abs(Pr - P).max()), total_max_abs=float(abs(P).max()),
                  rebuilt_minus_total_max_rel=float(abs(Pr - P).max() / abs(P).max()))
        rng = np.random.default_rng(12345)
        xr = rng.standard_normal(NU) * R.scale
        for nm, xx in [('random', xr), ('x_stored', R.x_stored), ('x_pass1', R.x_pass1)]:
            a_ = float(xx @ (P @ xx)); b_ = float(xx @ (Pr @ xx))
            s5['xPx_' + nm] = dict(total=a_, rebuilt=b_, rel=abs(a_ - b_) / abs(a_))
        try:
            sla.cholesky(P.toarray(), lower=True)
            s5['cholesky_ok'] = True
        except Exception as ex:
            s5['cholesky_ok'] = False; s5['cholesky_err'] = str(ex)
        selfchk['S5'] = s5

    # ---------------------------------------------------------- S7
    with step('selfcheck_S7'):
        s7 = {}
        for b in BLKS:
            rz = R.compute_rows(b, ('none',), lever_zero=True)
            d = blockdata(INB, b)
            exp = np.empty(R.N[b], np.int64)
            for a0 in range(0, R.N[b], 500000):
                e0 = min(R.N[b], a0 + 500000)
                jp = jb_of(np.array(d['pg_p'][a0:e0])); jn = jb_of(np.array(d['pg_n'][a0:e0]))
                exp[a0:e0] = ((np.array(d['iep'][a0:e0]).astype(np.int64) * 12 + jp) * 8 + np.array(d['ien'][a0:e0]).astype(np.int64)) * 12 + jn
            s7[b + '_differ'] = int((rz != exp).sum())
        selfchk['S7'] = s7

    # ---------------------------------------------------------- C: gradient
    with step('gradient'):
        xs = R.x_stored
        g, H, kept = R.grad_hess(xs, want_H=True, keep=True)
        c = sla.cho_factor(H, lower=True)
        sd48 = R.posterior(c)
        est48 = R.Afun @ xs
        U = R.fd_dirs
        dgn = np.array([-2 * U[k] @ g for k in range(5)])
        h = 1e-5
        dfd = []
        for k in range(5):
            Fp = R.F(xs + h * U[k]); Fm = R.F(xs - h * U[k])
            dfd.append((Fp - Fm) / (2 * h))
        dfd = np.array(dfd)
        np.savez(os.path.join(OUT, 'out_gradient.npz'), g_gn=g, directional_gn=dgn, directional_fd=dfd, sd48=sd48, est48=est48)
        log('directional gn', dgn, 'fd', dfd)
        log('max |g|/scale at stored', float(np.max(np.abs(g) / R.scale)))
        # S6: jacobian columns
        s6 = {}
        for ib, b in enumerate(BLKS):
            Jr = kept[b]['Jr']; dmu = kept[b]['dmu']; dv = kept[b]['dv']
            cn = np.sqrt(np.asarray(Jr.multiply(Jr).sum(axis=0)).ravel())
            cols = {}
            for nm, (lo_, hi_) in {'E': (0, 4608), 'O': (4608, 9216), 'K': (9216, 9264), 'L': (9264, 9312)}.items():
                cols[nm] = lo_ + int(np.argmax(cn[lo_:hi_]))
            res = {}
            B = R.B[b]
            for nm, j in cols.items():
                col_r = Jr[:, j].toarray().ravel(); col_mu = dmu[:, j]; col_v = dv[:, j]
                best = None
                allh = {}
                for hh in [1e-5, 1e-6, 1e-7]:
                    xp = xs.copy(); xm = xs.copy(); xp[j] += hh; xm[j] -= hh
                    sp_ = R.stats(b, ('x', xp)); sm_ = R.stats(b, ('x', xm))
                    msp = R.model_stats(B, sp_); msm = R.model_stats(B, sm_)
                    fr = (msp['mean'] - msm['mean']) * B['dil'] / (2 * hh)
                    fmu = (msp['mu'] - msm['mu']) / (2 * hh)
                    fv = (msp['v'] - msm['v']) / (2 * hh)
                    r_ = dict(J_row=float(np.max(np.abs(fr - col_r)) / np.max(np.abs(col_r))),
                              Jmu=float(np.max(np.abs(fmu - col_mu)) / np.max(np.abs(col_mu))),
                              Jv=float(np.max(np.abs(fv - col_v)) / np.max(np.abs(col_v))))
                    allh['h=%g' % hh] = r_
                res[nm + '_col%d' % j] = allh
            s6[b] = res
        selfchk['S6'] = s6
        del kept, H

    # ---------------------------------------------------------- D2: one step from x_pass1
    with step('step_D2'):
        g1, H1 = R.grad_hess(R.x_pass1)
        step_, c1 = R.newton_step(H1, g1)
        sd1 = R.posterior(c1)
        st48 = R.Afun @ step_
        np.savez(os.path.join(OUT, 'out_step.npz'), H_diag=np.diag(H1).copy(), g=g1, step=step_, step48=st48,
                 sd48_at_pass1=sd1, step48_in_sd=st48 / sd1, x_after=R.x_pass1 + step_)
        # H itself is 700 MB: written to the cache only as its Cholesky-free upper triangle summary -> not stored
        log('D2: max |step48 in sd|', float(np.max(np.abs(st48 / sd1))))
        del H1, c1

    # ---------------------------------------------------------- D: own solution
    with step('solve'):
        sp_path = os.path.join(OUT, 'cache', 'solve_state.npz')
        x, hist = R.solve(R.x_pass1, log, state_path=sp_path)
        Fx, px, prx, _ = R.F(x, detail=True)
        gx, Hx = R.grad_hess(x)
        dxn, cx = R.newton_step(Hx, gx)
        sdx = R.posterior(cx)
        symerr = float(np.max(np.abs(Hx - Hx.T)) / np.max(np.abs(Hx)))
        est = R.Afun @ x
        np.savez(os.path.join(OUT, 'out_solution.npz'), x=x, est48=est, sd48=sdx)
        Fst = R.F(R.x_stored)
        F1 = R.F(R.x_pass1)
        diff48 = (est - R.Afun @ R.x_stored) / sdx
        J_('out_solution.json', dict(chi2_parts=px, prior=prx, F=Fx, max_abs_g_over_scale=float(np.max(np.abs(gx) / R.scale)),
                                      iterations=len(hist), history=hist,
                                      stopping_rule='max_i |lam dx_i|/scale_i < 1e-3, cap 60, up to 5 halvings; start x_pass1',
                                      F_at_x_stored=Fst, F_at_x=Fx, F_at_x_pass1=F1,
                                      diff_to_stored_48_in_posterior_sd=diff48.tolist(),
                                      max_abs_diff_to_stored_48_in_sd=float(np.max(np.abs(diff48))),
                                      max_abs_dx_over_scale_to_stored=float(np.max(np.abs(x - R.x_stored) / R.scale))))
        selfchk['S8'] = dict(H_symmetry_rel=symerr, cholesky_ok=True,
                             newton_step_max_in_scale=float(np.max(np.abs(dxn) / R.scale)),
                             newton_step48_max_in_sd=float(np.max(np.abs(R.Afun @ dxn / sdx))))
        selfchk['S9'] = dict(F_solution=Fx, F_x_stored=Fst, F_x_pass1=F1)
        log('solution F', Fx, 'F stored', Fst, 'max diff48', float(np.max(np.abs(diff48))))
        del Hx, cx

    J_('selfchecks.json', selfchk)
    import numpy as _np
    J_('run_notes.json', dict(steps=steps, wall_total_s=time.time() - T00, main_peak_mb=peak_mb(),
                              worker_peak_mb_max_each=R.peaks['workers'], workers=4,
                              python=platform.python_version(), numpy=_np.__version__, scipy=scipy.__version__,
                              threads=dict(OMP=os.environ.get('OMP_NUM_THREADS'), OPENBLAS=os.environ.get('OPENBLAS_NUM_THREADS')),
                              accumulated_timing=R.timing))
    log('ALL DONE')


if __name__ == '__main__':
    main()
