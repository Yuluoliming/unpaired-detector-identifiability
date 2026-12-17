# -*- coding: utf-8 -*-
"""CPU forward-only implementation written from SPEC.md only (not from the project code) to test the SPEC.
Outputs A, B and the finite-difference part of C (h = 1e-5) into --out.  usage: python -B fgrev1_impl_fable.py --kit DIR --out DIR"""
import json, os, sys, time
import numpy as np
from scipy import sparse

ARG = lambda n, d: sys.argv[sys.argv.index(n) + 1] if n in sys.argv else d
KIT = ARG("--kit", "D:/otus_program_data/fgrev1_kit/smoke")
OUT = ARG("--out", "C:/Users/AhrixMarin/Desktop/otus_program/studies/FGREV1_fable_smoke")
IN = os.path.join(KIT, "inputs")
os.makedirs(OUT, exist_ok=True)
cfg = json.load(open(os.path.join(IN, "config.json")))
NU, NB, WI, KSS = 9312, 9216, 2, cfg["same_sign_factor_Z"]
MM, KB, EDGE = cfg["m_mu"], cfg["KB_GeV_per_cm"], cfg["edge_over_half_width"]
BD = cfg["band_J"]
sig = lambda z: 0.5 * (1.0 + np.tanh(0.5 * z))
wrap = lambda a: np.mod(a + np.pi, 2 * np.pi) - np.pi
jb = lambda ph: np.clip(np.floor((ph + np.pi) / (np.pi / 6.0)), 0, 11).astype(np.int64)


class Block:
    def __init__(self, name):
        self.name = name
        d = os.path.join(IN, name)
        L = lambda f: np.load(os.path.join(d, f + ".npy"))
        self.a = {}
        for s in "pn":
            for k in ("r", "c", "gpt", "ptd", "er", "pg", "grp", "cell", "lever_cm"):
                self.a[k + s] = L("%s_%s" % (k, s))
        for k in ("cdphi", "iep", "ien", "f_pair", "w"):
            self.a[k] = L(k)
        for s in "pn":
            self.a["grp" + s] = self.a["grp" + s].astype(np.int64)
            self.a["cell" + s] = self.a["cell" + s].astype(np.int64)
        self.n = self.a["w"].size
        self.data = dict(np.load(os.path.join(IN, name + "_data.npz")))
        self.bc = cfg["blocks"][name]
        self.par = {k: np.append(np.array(v), 0.0) for k, v in cfg["layer_parameters_by_group"][name].items()}

    # ---- 2.2: response, direction term, mass.  fields: None | ("x", x) | ("layer",)
    def muon(self, s, fld):
        a = self.a
        q = 1.0 if s == "p" else -1.0
        corr = a["grp" + s] < 4
        r, c, gpt, ptd = a["r" + s], a["c" + s], a["gpt" + s], a["ptd" + s]
        if fld is None:
            E = O = K = L = np.zeros(self.n)
        elif fld[0] == "x":
            x, cell = fld[1], a["cell" + s]
            E, O, K, L = x[cell], x[4608 + cell], x[9216 + cell // 96], x[9264 + cell // 96]
        else:
            g = a["grp" + s]
            E, O, K, L = (self.par[k][g] for k in ("a", "d", "kappa", "eps"))
        rp = np.where(corr, c + (1 + K) * (r - c) + E + q * (ptd / 45.0) * O - L / ptd, r)
        rho = np.where(corr, (r - c) * (1 + K), r - c)
        pt = gpt / (1 + rp)
        dphi = q * KB * a["lever_cm" + s] / gpt * rho
        return pt, dphi

    def chain(self, fld):
        a = self.a
        ptp, dp = self.muon("p", fld)
        ptn, dn = self.muon("n", fld)
        dl = dn - dp
        dgen = wrap(a["pgn"] - a["pgp"])
        sgn = np.where(dgen >= 0, 1.0, -1.0)
        drec = sgn * np.arccos(np.clip(a["cdphi"], -1, 1))
        a0 = dgen + a["f_pair"] * (drec - dgen)
        cosD = np.cos(a0) * np.cos(dl) - np.sin(a0) * np.sin(dl)
        Ep = np.sqrt((ptp * np.cosh(a["erp"])) ** 2 + MM ** 2)
        En = np.sqrt((ptn * np.cosh(a["ern"])) ** 2 + MM ** 2)
        m2 = 2 * MM ** 2 + 2 * (Ep * En - ptp * ptn * (cosD + np.sinh(a["erp"]) * np.sinh(a["ern"])))
        return np.sqrt(np.maximum(m2, 0.0)), dp, dn

    def rows(self, fld):
        a = self.a
        _, dp, dn = self.chain(fld)
        jp, jn = jb(wrap(a["pgp"] + dp)), jb(wrap(a["pgn"] + dn))
        return ((a["iep"].astype(np.int64) * 12 + jp) * 8 + a["ien"].astype(np.int64)) * 12 + jn

    # ---- 2.4 etc.
    def setup(self, row):
        self.row = row
        bc, d = self.bc, self.data
        m0 = bc["m0"]
        A = d["os"][:, 0, 0:6]
        with np.errstate(all="ignore"):
            self.s0d = A[:, 0]
            self.mean_d = A[:, 1] / A[:, 0]
            self.var_d = (A[:, 5] - 2 * self.mean_d * A[:, 4] + self.mean_d ** 2 * A[:, 3]) / A[:, 0] ** 2
        m0mass, _, _ = self.chain(None)
        x0 = m0mass - m0
        ws = self.a["w"] * sig((m0mass - bc["lo"]) / bc["tau"]) * sig((bc["hi"] - m0mass) / bc["tau"])
        S0 = np.bincount(row, ws, NB)
        S2 = np.bincount(row, ws ** 2, NB)
        with np.errstate(all="ignore"):
            neff0 = S0 ** 2 / S2
        valid = (self.s0d >= 100) & (neff0 >= 100) & np.isfinite(self.var_d) & (self.var_d > 0)
        self.bins = np.nonzero(valid)[0]
        self.rowidx = -np.ones(NB, dtype=np.int64)
        self.rowidx[self.bins] = np.arange(self.bins.size)
        ie_p, jp_, ie_n, jn_ = np.unravel_index(self.bins, (8, 12, 8, 12))
        key = (ie_p * 8 + ie_n) * 12 + ((jn_ - jp_) % 12)
        self.gkey, ginv = np.unique(key, return_inverse=True)
        self.g_of_row, self.G = ginv, self.gkey.size
        self.pair_bin = self.rowidx[row]                          # -1 if not valid
        self.pair_g = np.where(self.pair_bin >= 0, self.g_of_row[np.maximum(self.pair_bin, 0)], -1)
        self.inb = self.pair_bin >= 0
        h = d["hw"][1][self.gkey]
        self.glo, self.ghi, self.gtau = m0 - h, m0 + h, EDGE * h
        # side-band coefficients
        def coef(lo, hi, tau):
            out_H = np.zeros((lo.size, 3)); out_L = np.zeros((lo.size, 3))
            if self.name == "J":
                for i in range(lo.size):
                    aa, bb = lo[i] - m0, hi[i] - m0
                    xs = np.linspace(aa - 14 * tau[i], bb + 14 * tau[i], 8001)
                    s = sig((xs - aa) / tau[i]) * sig((bb - xs) / tau[i])
                    W = [np.trapz(s * xs ** k, xs) for k in range(4)]
                    cP = np.array([W[k] / (2 * 0.09) for k in range(3)])
                    cM = np.array([W[k + 1] / (2 * 0.215 * 0.09) for k in range(3)])
                    out_H[i], out_L[i] = cP + cM, cP - cM
            return out_H, out_L
        self.cH, self.cL = coef(self.glo, self.ghi, self.gtau)
        self.cH0, self.cL0 = coef(np.array([bc["lo"]]), np.array([bc["hi"]]), np.array([bc["tau"]]))
        # data aggregates per group
        agg = lambda arr: np.stack([np.bincount(self.g_of_row, arr[self.bins, ..., a] if arr.ndim == 2 else arr[self.bins, a], self.G) for a in range(arr.shape[-1])], axis=1)
        self.d_os = np.stack([np.bincount(self.g_of_row, d["os"][self.bins, WI, a], self.G) for a in range(8)], axis=1)
        self.d_os0 = np.stack([np.bincount(self.g_of_row, d["os"][self.bins, 0, a], self.G) for a in range(8)], axis=1)
        if self.name == "Z":
            self.d_ss = np.stack([np.bincount(self.g_of_row, d["ss"][self.bins, WI, a], self.G) for a in range(8)], axis=1)
            self.d_ss0 = np.stack([np.bincount(self.g_of_row, d["ss"][self.bins, 0, a], self.G) for a in range(8)], axis=1)
            Sd = [self.d_os[:, k] - KSS * self.d_ss[:, k] for k in range(3)]
            Cm = lambda j, k: self.d_os[:, 3 + j + k] + KSS ** 2 * self.d_ss[:, 3 + j + k]
            S00 = self.d_os0[:, 0] - KSS * self.d_ss0[:, 0]
            self.d_band = None
        else:
            self.d_band = np.stack([np.bincount(self.g_of_row, d["band"][self.bins, i], self.G) for i in range(2)], axis=1)
            NL, NH = self.d_band[:, 0], self.d_band[:, 1]
            Sd = [self.d_os[:, k] - (self.cH[:, k] * NH + self.cL[:, k] * NL) for k in range(3)]
            Cm = lambda j, k: self.d_os[:, 3 + j + k] + self.cH[:, j] * self.cH[:, k] * NH + self.cL[:, j] * self.cL[:, k] * NL
            S00 = self.d_os0[:, 0] - 0.0
            # frozen window uses frozen edges and the same band counts
            S00 = self.d_os0[:, 0] - (self.cH0[0, 0] * NH + self.cL0[0, 0] * NL)
        self.S0d = Sd[0]
        with np.errstate(all="ignore"):
            mu = Sd[1] / Sd[0]
            m2 = Sd[2] / Sd[0]
            v = m2 - mu ** 2
            gmu = np.stack([-mu, np.ones(self.G), np.zeros(self.G)], 1) / Sd[0][:, None]
            gv = np.stack([2 * mu ** 2 - m2, -2 * mu, np.ones(self.G)], 1) / Sd[0][:, None]
            C = np.stack([np.stack([Cm(j, k) for k in range(3)], 1) for j in range(3)], 1)
            var_mu = np.einsum("gi,gij,gj->g", gmu, C, gmu)
            var_v = np.einsum("gi,gij,gj->g", gv, C, gv)
            self.mu_d, self.v_d, self.var_mu, self.var_v = mu, v, var_mu, var_v
            raw0 = self.d_os0[:, 0]
            fg = np.clip(np.nan_to_num(1 - S00 / raw0, nan=0.0), 0, 0.9)
        self.fg = fg
        self.dil = 1 - fg[self.g_of_row]
        # layer
        st = self.stats("layer")
        self.neff_layer = st["neff"]
        lay = self.phi_sums("layer")
        with np.errstate(all="ignore"):
            self.var_m_ref = (lay["R4"] - 2 * lay["mean"] * lay["R3"] + lay["mean"] ** 2 * lay["R2"]) / lay["s0"] ** 2
        infl = 1 + self.S0d / np.maximum(self.neff_layer, 1e-300)
        ok = (self.S0d >= 400) & (self.neff_layer >= 400) & np.isfinite(mu) & np.isfinite(v) & np.isfinite(var_mu) & np.isfinite(var_v) & (var_mu > 0) & (var_v > 0)
        self.ok = ok
        self.y_mu, self.w_mu = np.where(ok, mu, 0.0), np.where(ok, 1 / (var_mu * infl), 0.0)
        self.y_v, self.w_v = np.where(ok, v, 0.0), np.where(ok, 1 / (var_v * infl), 0.0)
        self.y_r = self.mean_d[self.bins]
        self.w_r = 1.0 / (self.var_d[self.bins] + self.var_m_ref)

    def masses(self, fld):
        return self.chain(fld)[0]

    def phi_sums(self, fld):
        m = self.masses(None if fld is None else (fld if fld == "layer" else fld))
        bc = self.bc
        ws = self.a["w"] * sig((m - bc["lo"]) / bc["tau"]) * sig((bc["hi"] - m) / bc["tau"])
        sel = self.inb
        b, w, x = self.pair_bin[sel], ws[sel], (m - bc["m0"])[sel]
        n = self.bins.size
        s0 = np.bincount(b, w, n)
        with np.errstate(all="ignore"):
            mean = np.bincount(b, w * x, n) / s0
        return {"s0": s0, "mean": mean, "R2": np.bincount(b, w ** 2, n), "R3": np.bincount(b, w ** 2 * x, n), "R4": np.bincount(b, w ** 2 * x * x, n)}

    def stats(self, fld):
        m = self.masses(fld)
        bc = self.bc
        sel = self.inb
        g = self.pair_g[sel]
        x = (m - bc["m0"])[sel]
        wg = self.a["w"][sel] * sig((m[sel] - self.glo[g]) / self.gtau[g]) * sig((self.ghi[g] - m[sel]) / self.gtau[g])
        Gs = np.stack([np.bincount(g, wg * x ** k, self.G) for k in range(5)] + [np.bincount(g, wg ** 2, self.G)])
        Bn = np.zeros((2, self.G))
        if self.name == "J":
            w = self.a["w"][sel]
            Bn[0] = np.bincount(g, w * ((x >= -BD[1]) & (x < -BD[0])), self.G)
            Bn[1] = np.bincount(g, w * ((x >= BD[0]) & (x < BD[1])), self.G)
        S = [Gs[k] - self.cH[:, k] * Bn[1] - self.cL[:, k] * Bn[0] for k in range(3)]
        S0 = np.maximum(S[0], 1e-30)
        mu = S[1] / S0
        v = S[2] / S0 - mu ** 2
        with np.errstate(all="ignore"):
            neff = Gs[0] ** 2 / np.maximum(Gs[5], 1e-300)
        ph = self.phi_sums(fld)
        return {"Gs": Gs, "Bn": Bn, "mu": mu, "v": v, "S0": S0, "neff": neff, "mean": ph["mean"] * self.dil}

    def chi2(self, fld):
        st = self.stats(fld)
        e = self.y_r - st["mean"]
        sw = np.bincount(self.g_of_row, self.w_r, self.G)
        em = np.bincount(self.g_of_row, self.w_r * e, self.G) / sw
        c_phi = float((((e - em[self.g_of_row]) ** 2) * self.w_r).sum())
        c_mu = float((self.w_mu * (self.y_mu - st["mu"]) ** 2).sum())
        c_v = float((self.w_v * (self.y_v - st["v"]) ** 2).sum())
        return [c_phi, c_mu, c_v], st


def prior_matrix():
    z = np.load(os.path.join(IN, "prior.npz"))
    return sparse.coo_matrix((z["total_v"], (z["total_i"], z["total_j"])), shape=(NU, NU)).tocsr()


def main():
    t0 = time.time()
    tm = lambda s: print("%s (%.1f s)" % (s, time.time() - t0), flush=True)
    xs = np.load(os.path.join(IN, "x_stored.npy"))
    xa = np.load(os.path.join(IN, "x_pass1.npy"))
    P = prior_matrix()
    blocks = [Block("Z"), Block("J")]
    r1 = [b.rows(None) for b in blocks]
    r2 = [b.rows(("x", xa)) for b in blocks]
    tm("rows; pairs whose row changed %s" % [int((a != b).sum()) for a, b in zip(r1, r2)])
    for b, r in zip(blocks, r2):
        b.setup(r)
    tm("setup")
    zero = [b.chi2(None)[0] for b in blocks]
    stored, sts = [], []
    for b in blocks:
        c, st = b.chi2(("x", xs))
        stored.append(c)
        sts.append(st)
    pr = float(xs @ (P @ xs))
    json.dump({"chi2_parts_zero": zero, "prior_zero": 0.0, "chi2_parts_stored": stored, "prior_stored": pr,
               "rows": [{"phi_rows": int(b.bins.size), "groups": int(b.G), "group_rows_used": int(b.ok.sum())} for b in blocks]},
              open(os.path.join(OUT, "out_forward.json"), "w"), indent=1)
    tm("forward")
    arr = {}
    for b, st, tag, r1_, r2_ in zip(blocks, sts, ("Z_", "J_"), r1, r2):
        z = b.stats(None)
        for k, v in (("bins", b.bins), ("group_of_row", b.g_of_row), ("gkey", b.gkey), ("dil_r", b.dil), ("fg", b.fg), ("var_m_ref", b.var_m_ref), ("y_r", b.y_r), ("w_r", b.w_r),
                     ("y_mu", b.y_mu), ("w_mu", b.w_mu), ("y_v", b.y_v), ("w_v", b.w_v), ("ok", b.ok), ("S0_data", b.S0d), ("glo", b.glo), ("ghi", b.ghi), ("gtau", b.gtau),
                     ("cH", b.cH), ("cL", b.cL), ("d_os", b.d_os), ("neff_layer", b.neff_layer), ("mean_zero", z["mean"]), ("mu_zero", z["mu"]), ("v_zero", z["v"]),
                     ("mean_stored", st["mean"]), ("mu_stored", st["mu"]), ("v_stored", st["v"]), ("S0_stored", st["S0"]), ("neff_stored", st["neff"]), ("Gs_stored", st["Gs"]), ("Bn_stored", st["Bn"])):
            arr[tag + k] = v
        arr[tag + ("d_ss" if tag == "Z_" else "d_band")] = b.d_ss if tag == "Z_" else b.d_band
        arr[tag + "bin_pass1"], arr[tag + "bin_pass2"] = r1_.astype(np.int16), r2_.astype(np.int16)
    np.savez(os.path.join(OUT, "out_arrays.npz"), **arr)
    # C: finite differences h = 1e-5 (directional); the analytic g is not implemented here
    dirs = np.load(os.path.join(IN, "fd_directions.npy"))
    F = lambda x: sum(sum(b.chi2(("x", x))[0]) for b in blocks) + float(x @ (P @ x))
    h = 1e-5
    fd = [(F(xs + h * u) - F(xs - h * u)) / (2 * h) for u in dirs]
    np.savez(os.path.join(OUT, "out_gradient_fd.npz"), directional_fd=np.array(fd))
    tm("fd; F(x_stored) = %.9g ; fd %s" % (F(xs), fd))
    json.dump({"wall_s": time.time() - t0}, open(os.path.join(OUT, "run_notes.json"), "w"))


if __name__ == "__main__":
    main()
