# -*- coding: utf-8 -*-
"""otus_analysis.network -- the CPU-testable core of the network route (fields E, O, K, L on a 48 x 96 grid).

    grid       sizes, offsets, fine cells, coarse rows and offset groups, the width of O, the scale of the stop line
    helpers    white, soft, soft_g, chunks, t64 (the copies that each block class carried)
    prior      step one's bin and smoothness terms, step two's prior with the scale kind ("old", "wide"), the
               functionals, their prior sd, tiers, the strength ladder and pick
    direction  the lever-arm map (sha256 checked), the lookup, the shrink factor, the pair split, opening angles
    interp     the held-out interpolation fits (ho_fit), the templates of ni_fit, pool_mass
    solver     the Gauss-Newton of step two on duck-typed blocks, the closed form of the linear case
Not here: the chains and blocks over the cached pairs (Chain2, Chain3, ChainT, Block, BlockD), which need the GPU
kernel's caches.
"""
from . import direction, grid, helpers, interp, prior, solver  # noqa: F401
