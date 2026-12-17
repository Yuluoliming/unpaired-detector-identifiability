# -*- coding: utf-8 -*-
"""The stretch function: an MLP as the generator of the slope table (probe; CPU, torch).

Label: probe; my implementation (Fable), no second implementation.  Sandbox numbers, not results.

What it is.  The table of sf_par.py has one free ln slope per (|eta| group, pT node, z interval, side).  Here the
same 48 numbers come out of one small network:
    lam[g, n, k] = m_g + MLP(z feature, side, ln pT feature, group)
m_g: the group's common level (two free numbers, the frozen family's prior of kappa); the network (4 inputs, two
hidden layers of 16 tanh units, 369 weights) gives the deviation.  For the two inner z intervals, which have one
slope for both sides, the network is evaluated at both sides and averaged.  The network's weights carry a weight
decay alpha: with a large alpha the deviations vanish and the table is the frozen family's uniform stretch; with a
small alpha the network can reproduce any table.  What it adds to the table with independent priors is smoothness
across pT, z, side and group: a slope the data do not determine is filled in from its neighbours.

Training: the linearised model of sf_fit.py around a base point (shares f0 + Jf (unknowns - base)), bin variances
frozen at the table fit's, the three nuisances of every cell solved in closed form inside the loss (3 x 3 normal
equations, differentiable), the four shifts free with the family's priors.  L-BFGS from a zero-output start.
The network is used only through the table it generates, so one exact pass of the engine checks it.
alpha is chosen as the table's prior width is: leave one cell out, sum of the held-out chi2.
"""
import numpy as np
import torch

from sf_par import KNOTS, NG, NK, NLAM, NODES, NPT, NZ, SHIFT_IDX, SHIFT_PRIOR, k_meta
from sf_fit import KAPPA_PRIOR, NP, TRUST_LAM, TRUST_SHIFT

torch.set_default_dtype(torch.float64)
TAU = torch.tensor(np.concatenate([np.tile(TRUST_LAM, NG * NPT), TRUST_SHIFT]))
Z_MID = [0.5 * (KNOTS[j] + KNOTS[j + 1]) for j in range(NZ - 1)] + [KNOTS[-1] + 1.5]     # representative z of an interval


def features():
    """Inputs of the network for every table entry, both sides: (NLAM, 2, 4); weights of the two sides (NLAM, 2)."""
    X, W = np.zeros((NLAM, 2, 4)), np.zeros((NLAM, 2))
    ln = np.log(np.array(NODES))
    for g in range(NG):
        for n in range(NPT):
            for k in range(NK):
                j, side = k_meta(k)
                i = (g * NPT + n) * NK + k
                for s in (0, 1):
                    X[i, s] = (Z_MID[j] / 3.0, 2.0 * s - 1.0, 2.0 * (ln[n] - ln[0]) / (ln[-1] - ln[0]) - 1.0, 2.0 * g - 1.0)
                W[i] = (0.5, 0.5) if side < 0 else ((1.0, 0.0) if side == 0 else (0.0, 1.0))
    return torch.tensor(X), torch.tensor(W)


class Gen(torch.nn.Module):
    def __init__(self, hidden=16, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.net = torch.nn.Sequential(torch.nn.Linear(4, hidden), torch.nn.Tanh(), torch.nn.Linear(hidden, hidden), torch.nn.Tanh(),
                                       torch.nn.Linear(hidden, 1))
        with torch.no_grad():
            self.net[-1].weight.mul_(0.01)
            self.net[-1].bias.zero_()
        self.m = torch.nn.Parameter(torch.zeros(NG))
        self.shift = torch.nn.Parameter(torch.zeros(len(SHIFT_IDX)))          # in units of the priors
        self.X, self.W = features()
        self.grp = torch.arange(NLAM) // (NPT * NK)

    def lam(self):
        dev = (self.net(self.X).squeeze(-1) * self.W).sum(dim=1)
        dev = dev - dev.reshape(NG, NPT * NK).mean(dim=1)[self.grp]          # m_g is the group's level, as in the table's prior
        return self.m[self.grp] + dev

    def decay(self):
        return sum((p * p).sum() for n, p in self.net.named_parameters() if n.endswith("weight"))


def tensors(cells, lm, sig, skip=None):
    """Per-cell tensors of the linearised model (bins used only)."""
    out = []
    for i, cl in enumerate(cells):
        if i == skip:
            continue
        w = 1.0 / torch.tensor(sig[i]) ** 2
        out.append({"d": torch.tensor(cl["d"]), "ss": torch.tensor(cl["ss"]), "x": torch.tensor(cl["x"]), "w": w,
                    "f0": torch.tensor(lm["f0"][i]), "Jf": torch.tensor(lm["Jf"][i])})
    return out


def chi2_cells(T, delta):
    tot = []
    for c in T:
        f = c["f0"] + c["Jf"] @ delta
        A = torch.stack([f, c["ss"], c["x"] * c["ss"]], dim=1)
        Aw = A * c["w"][:, None]
        p = torch.linalg.solve(A.T @ Aw, Aw.T @ c["d"])
        r = c["d"] - A @ p
        tot.append((c["w"] * r * r).sum())
    return torch.stack(tot)


def loss_of(gen, T, lam0, sh0, alpha, trust=True):
    lam = gen.lam()
    shift = gen.shift * torch.tensor(SHIFT_PRIOR)
    delta = torch.cat([lam - lam0, shift - sh0])
    c2 = chi2_cells(T, delta).sum()
    prior = (gen.m / KAPPA_PRIOR).pow(2).sum() + gen.shift.pow(2).sum()
    tr = (delta / TAU).pow(2).sum() if trust else 0.0                        # the trust term of sf_fit.solve_lin, re-centred at every base
    return c2 + prior + alpha * gen.decay() + tr, c2


def train(cells, lm, sig, lam0, th0, alpha, skip=None, seed=0, start=None, iters=400):
    """Returns the generator, its ln slopes, the shifts, the data chi2 of the linearised model."""
    T = tensors(cells, lm, sig, skip)
    lam0t = torch.tensor(np.asarray(lam0, float))
    sh0 = torch.tensor(np.asarray(th0, float)[list(SHIFT_IDX)])
    gen = Gen(seed=seed)
    with torch.no_grad():
        if start is not None:
            gen.load_state_dict(start)
        else:
            n = NPT * NK
            gen.m.copy_(torch.stack([lam0t[g * n:(g + 1) * n].mean() for g in range(NG)]))
            gen.shift.copy_(sh0 / torch.tensor(SHIFT_PRIOR))
    opt = torch.optim.LBFGS(gen.parameters(), lr=1.0, max_iter=iters, tolerance_grad=1e-9, tolerance_change=1e-12, history_size=30,
                            line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        L, _ = loss_of(gen, T, lam0t, sh0, alpha)
        L.backward()
        return L

    for _ in range(4):
        opt.step(closure)
    with torch.no_grad():
        L, c2 = loss_of(gen, T, lam0t, sh0, alpha)
        lam = gen.lam().numpy().copy()
        shift = (gen.shift * torch.tensor(SHIFT_PRIOR)).numpy().copy()
        dec = float(alpha * gen.decay())
    return gen, lam, shift, float(c2), dec


def heldout(cells, lm, sig, lam0, th0, alpha, start=None):
    """Leave one cell out with the generator: the sum of the held-out cells' chi2 (their own nuisances fitted)."""
    import sf_fit as F
    per = {}
    for i, cl in enumerate(cells):
        gen, lam, shift, c2, L = train(cells, lm, sig, lam0, th0, alpha, skip=i, start=start, iters=200)
        delta = np.concatenate([lam - np.asarray(lam0), shift - np.asarray(th0)[list(SHIFT_IDX)]])
        f = lm["f0"][i] + lm["Jf"][i] @ delta
        p, pull, s2, mu = F.cell_fit(cl, f, lm["vf"][i], "fit")
        per[cl["name"]] = float(pull @ pull)
    return float(sum(per.values())), per
