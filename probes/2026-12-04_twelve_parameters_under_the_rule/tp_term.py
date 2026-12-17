# -*- coding: utf-8 -*-
"""The two model-side pieces of the rule, for the twelve-parameter model (probe).

Label: probe; my implementation (Fable), no second implementation.
Ziqing 2026-12-04: "做完接着做十二参数那一边".  What the network route already has (probes/2026-12-04_network_step2_
direction_term, probes/2026-12-03_decay_point_selection) is put on the twelve-parameter model without touching its
engines:

  (1) the stored direction follows the momentum error.  g3fit3_gpu.chunk_entries is wrapped: the pair's
      cos(delta phi), which enters only the mass, is replaced by
          D' = D_gen + f_pair (D_kernel - D_gen) + rotation(mu-) - rotation(mu+),
          rotation = q x 0.011392 x r_p(|eta|, pT) x rho / pT,   rho = (1 + kappa_group)(r - c)
      (the whole random momentum error, the data's extra width included; the deterministic part does not rotate;
      the kernel's own direction residual is shrunk by f_pair so that the width of the direction is not counted
      twice).  r_p is the lever-arm map measured in the full simulation, fixed, no unknown.  The code is
      ni_core.prep of the network route; only kappa replaces the field K.
  (2) the pass weight of the J/psi: the probability that both muons have a global track, the map ds_pass_net.pt
      measured in the data, at the pair's GENERATED kinematics (the closed-world check of 2026-12-04: a weight
      measured with reconstructed pT must be evaluated on the mass shell or at the truth).

Both engines (jtc_engine.run, zt_engine.run) look g3fit3_gpu.chunk_entries up at call time, so installing the
wrapper is enough for the term; the pass weight needs the engine's weights, so tp_engine.py copies the J/psi engine.
"""
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = os.path.dirname(HERE)
DS = os.path.join(PROBES, "2026-12-03_decay_point_selection")
for _p in (os.path.join(PROBES, "2026-12-04_network_interpolation"), DS):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import ni_core as NI  # noqa: E402

MAP_JSON = os.path.join(PROBES, "2026-12-04_network_step2_direction_term", "lever_arm_map.json")
PASS_NET = os.path.join(DS, "ds_pass_net.pt")
STATE = {"on": False, "maps": None, "orig": None, "GG": None, "last": None, "pass": None, "sym": False}
F64 = torch.float64


def get_pre(ch):
    """ni_core.prep of a chunk, kept on the chunk while it is the current one."""
    if "_pre" not in ch:
        last = STATE["last"]
        if last is not None and last is not ch:
            last.pop("_pre", None)                       # one chunk's worth of tensors at a time
        if STATE["maps"] is None:
            STATE["maps"] = NI.load_map(MAP_JSON)
        ch["_pre"] = NI.prep(ch, STATE["GG"].group4(ch["eta"]), STATE["maps"])
        STATE["last"] = ch
    return ch["_pre"]


def cos_dphi(ch, par):
    """cos of the stored opening angle in phi of every pair of the chunk, at the parameters par (g3fit.par4)."""
    GG = STATE["GG"]
    pre = get_pre(ch)
    kap = torch.cat([GG.t(np.asarray(par["kappa"], dtype=np.float64)), torch.zeros(1, dtype=F64, device=GG.S["dev"])])
    drive = {}
    for s in "pn":
        rho = pre["r_" + s] - pre["c_" + s]
        drive[s] = torch.where(pre["corr_" + s], (1.0 + kap[pre["g_" + s]]) * rho, rho)
    dl = -pre["lev_n"] * drive["n"] - pre["lev_p"] * drive["p"]            # rotation(mu-) - rotation(mu+)
    return pre["cos_split"] * torch.cos(dl) - pre["sin_split"] * torch.sin(dl)


def install(GG):
    """Wrap GG.chunk_entries once.  The term is applied while STATE['on'] is True."""
    if STATE["orig"] is not None:
        return
    STATE["GG"], STATE["orig"] = GG, GG.chunk_entries

    def chunk_entries(res, ch, par, form=None):
        if not STATE["on"]:
            return STATE["orig"](res, ch, par, form)
        ch2 = dict(ch)
        ch2["cdphi"] = cos_dphi(ch, par)
        return STATE["orig"](res, ch2, par, form)

    GG.chunk_entries = chunk_entries


def pass_weight(ch):
    """The J/psi pass probability of every pair of the chunk (tensor, pair order), at generated kinematics."""
    import ds_pass as P
    if STATE["pass"] is None:
        STATE["pass"] = P.load_net(PASS_NET)
    pnet, psc = STATE["pass"]
    pre = get_pre(ch)
    g = lambda k: pre[k].cpu().numpy()
    eps = P.predict(pnet, P.features(pre["d_gen"], g("gpt_p"), g("gpt_n"), g("eg_p"), g("eg_n"), psc))
    if STATE["sym"]:
        # control: the map made symmetric under (charge exchange x mirror in phi), which leaves D unchanged and
        # swaps the two muons' pT and eta.  It then carries no charge asymmetry of its own.
        eps = 0.5 * (eps + P.predict(pnet, P.features(pre["d_gen"], g("gpt_n"), g("gpt_p"), g("eg_n"), g("eg_p"), psc)))
    return torch.as_tensor(np.ascontiguousarray(eps), dtype=F64, device=STATE["GG"].S["dev"])


def x_equivalent(par):
    """The network route's unknown vector [E, O, K, L] that equals a twelve-parameter point with c = s = 0:
    E = a, O = d, K = kappa, L = eps of the |eta| group of each of the 48 eta rows (for the known answer)."""
    eta_c = -2.4 + 0.1 * (np.arange(NI.NEg) + 0.5)
    grp = np.clip(np.searchsorted(np.array([0.6, 1.2, 1.8, 2.4]), np.abs(eta_c), side="right"), 0, 3)
    a, d, k, e = (np.asarray(par[n], dtype=np.float64)[grp] for n in ("a", "d", "kappa", "eps"))
    return np.concatenate([np.repeat(a, NI.NPg), np.repeat(d, NI.NPg), k, e])
