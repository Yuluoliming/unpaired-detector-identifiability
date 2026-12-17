# -*- coding: utf-8 -*-
"""otus_analysis.kernel -- one kernel-pass engine for the model tables (the frozen G3 kernel, the correction layer
at many thetas on the same draws, per-cell or fine sums), and the pools it reads.

    from otus_analysis.kernel import Engine, cell_table
    eng = Engine(rng="torch", piece=2_000_000)
    out = eng.run("Z", [(pool, {"ATU": w}, [20261129])], {"t0": None}, {"t0": ["ATU.none.all.cell.std6"]})
    table = cell_table(out["sums"][("t0", spec("ATU.none.all.cell.std6"))], out["cells"])

See engine.py for the arguments and what replaced what.
"""
from .engine import (Engine, RES, Spec, as_spec, cell_table, fine_moments, load_gg, load_libs,  # noqa: F401
                     model_errors, moments, spec, spec_name)
from .pools import check_pool, read_ztg1r_pool, ztg1r_part_files  # noqa: F401
