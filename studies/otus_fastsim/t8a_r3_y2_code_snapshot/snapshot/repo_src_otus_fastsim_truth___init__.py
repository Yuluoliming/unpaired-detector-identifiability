# -*- coding: utf-8 -*-
"""Truth-pair construction for the P3 embedded-truth pipeline (T8a).

Modules
-------
rebuild
    Exact-mass rebuild of an observed dimuon pair, copied from
    dimuon_anchor/code/otus_core/physics.py (T8a U0.2).
embed
    Peak/sideband windows and deterministic peak subsampling (T8a U5).
"""
from __future__ import annotations

from .embed import (
    MAX_PAIRS,
    SPECS,
    VARIANT_SPECS,
    WindowSpec,
    classify,
    scale_sideband_weights,
    select_deterministic,
)
from .rebuild import (
    MASSES,
    M_MU,
    boost_rest_frame,
    kin_from_muons,
    mass_of,
    muons_from_kinematics,
    pair_observables_from_muons,
    rebuild_at_mass_4vec,
    rebuild_pairs,
    rescale_mass_4vec,
    rest_frame_direction,
    y_of,
)

__all__ = [
    "MASSES",
    "M_MU",
    "MAX_PAIRS",
    "SPECS",
    "VARIANT_SPECS",
    "WindowSpec",
    "boost_rest_frame",
    "classify",
    "kin_from_muons",
    "mass_of",
    "muons_from_kinematics",
    "pair_observables_from_muons",
    "rebuild_at_mass_4vec",
    "rebuild_pairs",
    "rescale_mass_4vec",
    "rest_frame_direction",
    "scale_sideband_weights",
    "select_deterministic",
    "y_of",
]
