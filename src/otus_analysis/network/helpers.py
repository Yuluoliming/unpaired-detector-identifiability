# -*- coding: utf-8 -*-
"""otus_analysis.network.helpers -- the small torch helpers that every block class of the route carried a copy of.

    white   sqrt(w) x (V with the weighted mean of each offset group removed)
            (Block.white of nc_gn, nj_joint, ns_step2; BlockD.white of nd_step2)
    soft    the smooth mass window, a product of two sigmoids of width tau (Block.soft of nj_joint, ns_step2, nd_step2)
    soft_g  the same with one window per group (nd_step2.BlockD.soft_g)
    chunks  slices of at most `size` pairs (Block.chunks of nc_gn, nj_joint, ns_step2, nd_step2)
    t64     a float64 tensor on a device (the probes' T64)
The probes kept their tensors on one module-level device, DEV = cuda; here the device is the one of the input
tensors, and functions that make a tensor from nothing take device= with the old value as default.
"""
import torch

F64 = torch.float64
DEVICE = "cuda"                 # the probes' DEV
CHUNK = 1_000_000               # ns_step2.CHUNK, nd_step2 (nj_joint, nc_gn: 1,500,000)
CHUNK_STEP1 = 1_500_000


def t64(a, device=DEVICE):
    """A float64 tensor of a (array, list or scalar) on a device."""
    return torch.as_tensor(a, dtype=F64, device=device)


def white(V, w, grp, n_groups):
    """sqrt(w) x (V with the w-weighted mean of each group removed); V a vector or a matrix of columns, grp the
    group (int64 tensor) of every row, n_groups their number.  Groups with zero weight are left as they are."""
    V2 = V if V.dim() == 2 else V[:, None]
    sw = torch.zeros(n_groups, dtype=F64, device=V.device).index_add_(0, grp, w)
    m = torch.zeros((n_groups, V2.shape[1]), dtype=F64, device=V.device).index_add_(0, grp, w[:, None] * V2) \
        / torch.clamp(sw, min=1e-300)[:, None]
    out = (V2 - m[grp]) * torch.sqrt(w)[:, None]
    return out if V.dim() == 2 else out[:, 0]


def soft(m, lo, hi, tau):
    """Smooth window of masses m: sigmoid((m - lo) / tau) x sigmoid((hi - m) / tau)."""
    return torch.sigmoid((m - lo) / tau) * torch.sigmoid((hi - m) / tau)


def soft_g(m, gi, glo, ghi, gtau):
    """Smooth window with the edges and width of group gi of each mass (tensors glo, ghi, gtau by group)."""
    return torch.sigmoid((m - glo[gi]) / gtau[gi]) * torch.sigmoid((ghi[gi] - m) / gtau[gi])


def chunks(n, size=CHUNK):
    """Slices covering range(n) in pieces of at most size."""
    return [slice(a, min(a + size, n)) for a in range(0, n, size)]
