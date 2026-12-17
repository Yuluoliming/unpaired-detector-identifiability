"""FGREV2 driver pieces: setup, objective, gradient, Hessian, solve."""
import os, json, time
import numpy as np
import scipy.sparse as sp
import scipy.linalg as sla
from scipy.special import expit
from fglib import *
import fglib

BLKS = ['Z', 'J']


class Run:
    def __init__(self, inbase, out, nproc=4):
        self.inbase = inbase
        self.out = out
        os.makedirs(out, exist_ok=True)
        self.cfg = json.load(open(os.path.join(inbase, 'config.json')))
        self.data = {b: dict(np.load(os.path.join(inbase, b + '_data.npz'))) for b in BLKS}
        pz = np.load(os.path.join(inbase, 'prior.npz'))
        self.pz = {k: pz[k] for k in pz.files}
        self.P = sp.coo_matrix((self.pz['total_v'], (self.pz['total_i'], self.pz['total_j'])),
                               shape=(NU, NU)).tocsr()
        self.scale = np.load(os.path.join(inbase, 'scale.npy'))
        self.Afun = np.load(os.path.join(inbase, 'functionals_A.npy'))
        self.x_pass1 = np.load(os.path.join(inbase, 'x_pass1.npy'))
        self.x_stored = np.load(os.path.join(inbase, 'x_stored.npy'))
        self.fd_dirs = np.load(os.path.join(inbase, 'fd_directions.npy'))
        self.N = {b: npairs(inbase, b) for b in BLKS}
        self.pool = get_pool(nproc)
        self.timing = {}
        self.peaks = {'main': 0.0, 'workers': 0.0}
        self.B = {}
        self.rows1 = {}
        self.rows2 = {}

    # ------------------------------------------------------------ helpers
    def tick(self, name, t0):
        self.timing[name] = self.timing.get(name, 0.0) + time.time() - t0
        self.peaks['main'] = max(self.peaks['main'], peak_mb())

    def pool_map(self, fn, tasks):
        res = self.pool.map(fn, tasks, chunksize=1)
        return res

    # ------------------------------------------------------------ rows
    def compute_rows(self, blk, spec, lever_zero=False):
        t0 = time.time()
        tasks = [(self.inbase, blk, a, b, spec, lever_zero) for a, b in chunks(self.N[blk], NCH)]
        res = self.pool_map(task_rows, tasks)
        self.peaks['workers'] = max(self.peaks['workers'], max(r[1] for r in res))
        self.tick('rows', t0)
        return np.concatenate([r[0] for r in res])

    # ------------------------------------------------------------ band coefficients
    @staticmethod
    def band_coefs(a, b, tau):
        a = np.atleast_1d(np.asarray(a, float)); b = np.atleast_1d(np.asarray(b, float))
        tau = np.atleast_1d(np.asarray(tau, float))
        xs = np.linspace(a - 14 * tau, b + 14 * tau, 8001, axis=-1)
        s = expit((xs - a[:, None]) / tau[:, None]) * expit((b[:, None] - xs) / tau[:, None])
        W = np.stack([np.trapz(s * xs ** k, xs, axis=-1) for k in range(4)], axis=1)  # G x 4
        D = 0.09; u = 0.215
        cP = W[:, 0:3] / (2 * D)
        cM = W[:, 1:4] / (2 * u * D)
        return cP + cM, cP - cM

    # ------------------------------------------------------------ setup of one block (pass 2 rows given)
    def setup_block(self, blk, rows, tag=''):
        t0 = time.time()
        cfgb = self.cfg['blocks'][blk]
        m0, lo, hi, tau = cfgb['m0'], cfgb['lo'], cfgb['hi'], cfgb['tau']
        isJ = blk == 'J'
        d = self.data[blk]
        # data rows, frozen window
        A = d['os'][:, 0, 0:6]
        with np.errstate(all='ignore'):
            s0d = A[:, 0]
            mean_d = A[:, 1] / A[:, 0]
            var_d = (A[:, 5] - 2 * mean_d * A[:, 4] + mean_d ** 2 * A[:, 3]) / A[:, 0] ** 2
        # model 'no x' sums per row with pass-2 rows
        tasks = [(self.inbase, blk, a, b, rows[a:b], lo, hi, tau) for a, b in chunks(self.N[blk], NCH)]
        res = self.pool_map(task_nox, tasks)
        S0b = sum(r[0] for r in res); S2b = sum(r[1] for r in res)
        self.peaks['workers'] = max(self.peaks['workers'], max(r[2] for r in res))
        with np.errstate(all='ignore'):
            neff0 = S0b ** 2 / S2b
            valid = (s0d >= 100) & (neff0 >= 100) & np.isfinite(var_d) & (var_d > 0)
        bins = np.nonzero(valid)[0].astype(np.int64)
        nrow = len(bins)
        ip, jp, ie, jn = np.unravel_index(bins, (8, 12, 8, 12))
        key = (ip * 8 + ie) * 12 + ((jn - jp) % 12)
        gkey = np.unique(key)
        G = len(gkey)
        gor = np.searchsorted(gkey, key)
        h = d['hw'][1][gkey]
        assert np.all(np.isfinite(h)), 'NaN half width for a valid group'
        glo = m0 - h; ghi = m0 + h; gtau = EDGE * h
        rowpos = -np.ones(NBIN, np.int32); rowpos[bins] = np.arange(nrow)
        rowg = -np.ones(NBIN, np.int32); rowg[bins] = gor
        # data aggregates
        def agg(arr, wi=None):
            if wi is not None:
                arr = arr[:, wi, :]
            sub = arr[bins]
            return np.stack([np.bincount(gor, sub[:, a], G) for a in range(sub.shape[1])], axis=1)
        d_os = agg(d['os'], 2); d_os0 = agg(d['os'], 0)
        d_ss = agg(d['ss'], 2) if not isJ else None
        d_ss0 = agg(d['ss'], 0) if not isJ else None
        if isJ:
            band = d['band'][bins]
            d_band = np.stack([np.bincount(gor, band[:, 0], G), np.bincount(gor, band[:, 1], G)], axis=1)
            cH, cL = self.band_coefs(glo - m0, ghi - m0, gtau)
            cH0, cL0 = self.band_coefs(np.full(1, lo - m0), np.full(1, hi - m0), np.full(1, tau))
            cH0 = cH0[0]; cL0 = cL0[0]
        else:
            d_band = None
            cH = np.zeros((G, 3)); cL = np.zeros((G, 3))
        kss = self.cfg['same_sign_factor_Z']

        def bgsub(dos, dss, c_H, c_L, band_):
            S = np.zeros((G, 3))
            for k in range(3):
                if isJ:
                    S[:, k] = dos[:, k] - (c_H[..., k] * band_[:, 1] + c_L[..., k] * band_[:, 0])
                else:
                    S[:, k] = dos[:, k] - kss * dss[:, k]
            return S
        Sp = bgsub(d_os, d_ss, cH, cL, d_band)
        # frozen window dilution
        if isJ:
            Sp0f = d_os0[:, 0] - (cH0[0] * d_band[:, 1] + cL0[0] * d_band[:, 0])
        else:
            Sp0f = d_os0[:, 0] - kss * d_ss0[:, 0]
        raw0 = d_os0[:, 0]
        with np.errstate(all='ignore'):
            fg = np.clip(np.nan_to_num(1 - Sp0f / raw0, nan=0.0), 0, 0.9)
        dil = 1 - fg[gor]
        with np.errstate(all='ignore'):
            mu_d = Sp[:, 1] / Sp[:, 0]
            m2_d = Sp[:, 2] / Sp[:, 0]
            v_d = m2_d - mu_d ** 2
            Cm = np.zeros((G, 3, 3))
            for j in range(3):
                for k in range(3):
                    Cm[:, j, k] = d_os[:, 3 + j + k]
                    if isJ:
                        Cm[:, j, k] += cH[:, j] * cH[:, k] * d_band[:, 1] + cL[:, j] * cL[:, k] * d_band[:, 0]
                    else:
                        Cm[:, j, k] += kss ** 2 * d_ss[:, 3 + j + k]
            gmu = np.stack([-mu_d, np.ones(G), np.zeros(G)], axis=1) / Sp[:, 0][:, None]
            gv = np.stack([2 * mu_d ** 2 - m2_d, -2 * mu_d, np.ones(G)], axis=1) / Sp[:, 0][:, None]
            var_mu = np.einsum('gj,gjk,gk->g', gmu, Cm, gmu)
            var_v = np.einsum('gj,gjk,gk->g', gv, Cm, gv)
        T = dict(nrow=nrow, G=G, rowpos=rowpos, rowg=rowg, glo=glo, ghi=ghi, gtau=gtau,
                 lo=lo, hi=hi, tau=tau, m0=m0, isJ=isJ)
        # layer
        lp = {k: np.array(self.cfg['layer_parameters_by_group'][blk][k]) for k in ['a', 'd', 'kappa', 'eps']}
        sums = self.stats_one(blk, rows, T, ('layer', lp), False)
        with np.errstate(all='ignore'):
            neff_layer = sums['Gs'][0] ** 2 / sums['Gs'][5]
            mean_lay = sums['s1'] / sums['s0']
            var_m_ref = (sums['R4'] - 2 * mean_lay * sums['R3'] + mean_lay ** 2 * sums['R2']) / sums['s0'] ** 2
            infl = 1 + Sp[:, 0] / np.maximum(neff_layer, 1e-300)
            ok = (Sp[:, 0] >= 400) & (neff_layer >= 400) & np.isfinite(mu_d) & np.isfinite(v_d) & \
                 np.isfinite(var_mu) & np.isfinite(var_v) & (var_mu > 0) & (var_v > 0)
            y_mu = np.where(ok, mu_d, 0.0); y_v = np.where(ok, v_d, 0.0)
            w_mu = np.where(ok, 1 / (var_mu * infl), 0.0); w_v = np.where(ok, 1 / (var_v * infl), 0.0)
            y_r = mean_d[bins]
            w_r = 1 / (var_d[bins] + var_m_ref)
        B = dict(blk=blk, isJ=isJ, T=T, nrow=nrow, G=G, bins=bins, gor=gor, gkey=gkey, dil=dil, fg=fg,
                 var_m_ref=var_m_ref, y_r=y_r, w_r=w_r, y_mu=y_mu, w_mu=w_mu, y_v=y_v, w_v=w_v, ok=ok,
                 S0_data=Sp[:, 0], glo=glo, ghi=ghi, gtau=gtau, cH=cH, cL=cL, d_os=d_os, d_ss=d_ss,
                 d_band=d_band, neff_layer=neff_layer, rows=rows, s0d=s0d, S0b=S0b, S2b=S2b,
                 mu_d=mu_d, v_d=v_d, Sp=Sp)
        self.B[blk] = B
        self.tick('setup', t0)
        return B

    # ------------------------------------------------------------ sums
    def stats_one(self, blk, rows, T, spec, deriv):
        t0 = time.time()
        tasks = [(self.inbase, blk, a, b, rows[a:b], T, spec, deriv) for a, b in chunks(self.N[blk], NCH)]
        res = self.pool_map(task_stats, tasks)
        self.peaks['workers'] = max(self.peaks['workers'], max(r['peak'] for r in res))
        out = {}
        for k in ['s0', 's1', 'R2', 'R3', 'R4', 'Gs', 'Bn']:
            out[k] = sum(r[k] for r in res)
        out['nsel'] = sum(r['nsel'] for r in res)
        if deriv:
            Ts = [r['T'] for r in res if r['T'] is not None]
            tot = Ts[0]
            for t in Ts[1:]:
                tot = tot + t
            out['T'] = tot
        self.tick('stats_deriv' if deriv else 'stats', t0)
        return out

    def stats(self, blk, spec, deriv=False):
        B = self.B[blk]
        return self.stats_one(blk, B['rows'], B['T'], spec, deriv)

    # ------------------------------------------------------------ model statistics from sums
    def model_stats(self, B, s):
        G = B['G']
        with np.errstate(all='ignore'):
            mean = s['s1'] / s['s0']
        Gs, Bn = s['Gs'], s['Bn']
        S = np.zeros((3, G))
        for k in range(3):
            S[k] = Gs[k]
            if B['isJ']:
                S[k] = Gs[k] - B['cH'][:, k] * Bn[1] - B['cL'][:, k] * Bn[0]
        S0 = np.maximum(S[0], 1e-30)
        mu = S[1] / S0
        m2 = S[2] / S0
        v = m2 - mu ** 2
        with np.errstate(all='ignore'):
            neff = Gs[0] ** 2 / Gs[5]
        return dict(mean=mean, mu=mu, m2=m2, v=v, S0=S0, neff=neff, Gs=Gs, Bn=Bn)

    def chi2_parts(self, B, s):
        ms = self.model_stats(B, s)
        e = B['y_r'] - ms['mean'] * B['dil']
        w = B['w_r']; gor = B['gor']; G = B['G']
        ebar = np.bincount(gor, w * e, G) / np.bincount(gor, w, G)
        rwu = e - ebar[gor]
        chi_phi = float(np.sum(w * rwu ** 2))
        ok = B['ok']
        chi_mu = float(np.sum(B['w_mu'][ok] * (B['y_mu'][ok] - ms['mu'][ok]) ** 2))
        chi_v = float(np.sum(B['w_v'][ok] * (B['y_v'][ok] - ms['v'][ok]) ** 2))
        return [chi_phi, chi_mu, chi_v], ms, e, rwu

    def prior_term(self, x):
        return float(x @ (self.P @ x))

    def F(self, x, detail=False):
        spec = ('x', x)
        parts = []; mss = []
        for blk in BLKS:
            s = self.stats(blk, spec)
            p, ms, _, _ = self.chi2_parts(self.B[blk], s)
            parts.append(p); mss.append(ms)
        pr = self.prior_term(x)
        F = sum(sum(p) for p in parts) + pr
        if detail:
            return F, parts, pr, mss
        return F

    # ------------------------------------------------------------ gradient and Hessian
    def grad_hess(self, x, want_H=True, keep=False):
        spec = ('x', x)
        g = -(self.P @ x)
        H = None
        if want_H:
            H = self.P.toarray()
        kept = {}
        for blk in BLKS:
            B = self.B[blk]
            nrow, G = B['nrow'], B['G']
            s = self.stats(blk, spec, deriv=True)
            T = s['T']
            p, ms, e, rwu = self.chi2_parts(B, s)
            T1 = T[:nrow]; T2 = T[nrow:2 * nrow]
            dS = [T[2 * nrow + k * G: 2 * nrow + (k + 1) * G] for k in range(3)]
            mean = ms['mean']
            Jr = sp.diags(B['dil'] / s['s0']) @ (T1 - sp.diags(mean) @ T2)
            Jr = Jr.tocsr()
            w = B['w_r']; gor = B['gor']
            g += Jr.T @ (w * rwu)
            # group-mean-subtracted whitened Jacobian
            Mg = sp.csr_matrix((w, (gor, np.arange(nrow))), shape=(G, nrow))
            Ag = Mg @ Jr  # G x NU sparse
            Wg = np.bincount(gor, w, G)
            Mean_g = (sp.diags(1 / Wg) @ Ag).toarray()
            if keep:
                kept[blk] = dict(Jr=Jr)
            if want_H:
                Jd = Jr.toarray()
                Jd -= Mean_g[gor]
                Jd *= np.sqrt(w)[:, None]
                H += Jd.T @ Jd
                del Jd
            # mu and v
            S0 = ms['S0']
            dS0 = dS[0].toarray(); dS1 = dS[1].toarray(); dS2 = dS[2].toarray()
            dmu = (dS1 - ms['mu'][:, None] * dS0) / S0[:, None]
            dv = (dS2 - ms['m2'][:, None] * dS0) / S0[:, None] - 2 * ms['mu'][:, None] * dmu
            del dS0, dS1, dS2
            ok = B['ok']
            rmu = np.where(ok, B['w_mu'] * (B['y_mu'] - ms['mu']), 0.0)
            rv = np.where(ok, B['w_v'] * (B['y_v'] - ms['v']), 0.0)
            g += dmu.T @ rmu + dv.T @ rv
            if keep:
                kept[blk]['dmu'] = dmu; kept[blk]['dv'] = dv; kept[blk]['ms'] = ms; kept[blk]['s'] = s
            if want_H:
                Jm = dmu * np.sqrt(B['w_mu'])[:, None]
                H += Jm.T @ Jm
                Jv = dv * np.sqrt(B['w_v'])[:, None]
                H += Jv.T @ Jv
                del Jm, Jv
            del dmu, dv
        if keep:
            return g, H, kept
        return g, H

    def newton_step(self, H, g):
        c = sla.cho_factor(H, lower=True, overwrite_a=False)
        return sla.cho_solve(c, g), c

    def posterior(self, c):
        Z = sla.cho_solve(c, self.Afun.T)
        return np.sqrt(np.diag(self.Afun @ Z))

    # ------------------------------------------------------------ solve loop
    def solve(self, x0, log, state_path=None, cap=60, tol=1e-3):
        x = x0.copy()
        F = self.F(x)
        hist = []
        it0 = 0
        if state_path and os.path.exists(state_path):
            st = np.load(state_path)
            x = st['x']; it0 = int(st['it']); F = self.F(x)
            log('resumed at iteration %d' % it0)
        for it in range(it0, cap):
            t0 = time.time()
            g, H = self.grad_hess(x)
            dx, c = self.newton_step(H, g)
            del H
            lam = 1.0
            Fcur = F
            Ftrial = None
            for _ in range(5):
                Ftrial = self.F(x + lam * dx)
                if Ftrial <= Fcur:
                    break
                lam /= 2
            x = x + lam * dx
            F = self.F(x) if not (Ftrial is not None and lam == lam and Ftrial <= Fcur) else Ftrial
            stepmax = float(np.max(np.abs(lam * dx) / self.scale))
            hist.append(dict(it=it + 1, F_before=Fcur, F_after=F, lam=lam, stepmax=stepmax))
            log('iter %d  F %.6f -> %.6f  lam %g  max|lam dx|/scale %.3e  (%.0fs)' % (it + 1, Fcur, F, lam, stepmax, time.time() - t0))
            if state_path:
                np.savez(state_path, x=x, it=it + 1)
            if stepmax < tol:
                break
        return x, hist
