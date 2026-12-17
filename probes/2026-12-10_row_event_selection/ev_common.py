# -*- coding: utf-8 -*-
"""Shared paths and loaders of the event-selection probe (probe; CPU)."""
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = os.path.dirname(HERE)
XDIR = "D:/otus_program_data/probe_cache/event_selection_2026-12-10"
OUTDIR = "D:/otus_program_data/probe_cache/event_selection_2026-12-10"
for p in ("2026-12-03_network_step2_data", "2026-12-03_displaced_charmonium", "2026-12-09_global_track_rule", "2026-12-03_heldout_interpolation",
          "2026-12-04_network_interpolation", "2026-12-03_decay_point_selection"):
    sys.path.insert(0, os.path.join(PROBES, p))
sys.stdout.reconfigure(encoding="utf-8")


def load_x(rng, sign=None):
    """X pairs of a range as dicts (float64 arrays like the existing readers); sign: None both, 'os', 'ss'."""
    outs = []
    for tag in ("B", "C"):
        with np.load(os.path.join(XDIR, "X_%s_%s.npz" % (rng, tag))) as d:
            v = {k: np.asarray(d[k]) for k in d.files}
        if sign is not None:
            s = v["os"] if sign == "os" else ~v["os"]
            v = {k: a[s] for k, a in v.items()}
        outs.append(v)
    return outs
