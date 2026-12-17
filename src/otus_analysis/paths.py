# -*- coding: utf-8 -*-
"""otus_analysis.paths -- one registry of where things are.

Does: names every location the analysis reads (the repository's folders, the frozen payloads, the probe folders
whose files are inputs of the current analysis, and the data on D:), so that no module builds a path from its own
__file__ and no script inserts another folder into sys.path.
Reads: nothing at import.  Writes: nothing.

    from otus_analysis import paths
    paths.ROOT                         the repository root (derived from this file's place under src/)
    paths.loc("bg_layer")              a registered location, as an absolute path
    paths.loc("bg_layer", "cache.npz") the same, joined with a relative part
    paths.check(["bg_layer", ...])     which registered locations exist (used by the dry run)

The registry only names places.  What a step reads from a place (which file, which sha256) is said by the step
itself (otus_analysis.fit.config, the pipeline of otus_analysis.__main__).
"""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# name -> path relative to ROOT (or absolute when it is outside the repository)
# The typed layout of 2026-12-08 (M4, _merge/M4_legacy_dissolve): the predecessor projects are split by type into
# the folders below (src/otus_fastsim, scripts/<project>, studies/<project>, ...), their input data are on D:, the
# interpreter is .venv/.  No view of the old places is kept; every old path in code was rewritten.
_REG = {
    # repository folders
    "probes": "probes",
    "studies": "studies",
    "task_book": "task_book",
    "figures": "figures",
    "index": "index",
    "tests": "tests",
    "scripts": "scripts",
    "data": "data",
    "docs": "docs",
    "audit": "_audit",
    "archive": "archive",
    "venv": ".venv",
    "configs": "configs",
    # the predecessor projects, split by type (M4); their git histories are under archive/git_history
    "git_history": os.path.join("archive", "git_history"),
    "fastsim_package": os.path.join("src", "otus_fastsim"),
    "fastsim_tests": os.path.join("tests", "otus_fastsim"),
    "fastsim_scripts": os.path.join("scripts", "otus_fastsim"),
    "fastsim_studies": os.path.join("studies", "otus_fastsim"),
    "fastsim_data": "D:/otus_program_data/otus_fastsim",
    "fastsim_artifacts": "D:/otus_program_data/otus_fastsim/artifacts",
    "anchor_scripts": os.path.join("scripts", "dimuon_anchor"),
    "anchor_studies": os.path.join("studies", "dimuon_anchor"),
    "anchor_data": "D:/otus_program_data/dimuon_anchor",
    "anchor_datasets": "D:/otus_program_data/dimuon_anchor/datasets",
    "otus_scripts": os.path.join("scripts", "otus"),
    "otus_studies": os.path.join("studies", "otus"),
    "otus_data": "D:/otus_program_data/otus/data",
    # frozen code that is loaded, never copied (sha256 checked by the loader)
    "g3_payload": os.path.join("task_book", "G3_payload"),
    "fastsim_src": "src",
    # inputs of the twelve-parameter fit (all written by probes of 2026-11-29 to 2026-12-04; kept in place)
    "fit_library": os.path.join("probes", "2026-11-29_fit_library"),
    "bg_layer": os.path.join("probes", "2026-11-29_background_layer"),
    "jtc_tables": os.path.join("probes", "2026-12-03_jpsi_table_cut_after_kernel"),
    "z_table_weighted": os.path.join("probes", "2026-12-03_z_table_weighted"),
    "tables_at_solution": os.path.join("probes", "2026-12-03_tables_at_solution"),
    "rebuild": os.path.join("probes", "2026-12-03_rebuild"),
    "fit_v2": os.path.join("probes", "2026-12-03_fit_v2"),
    "fitrev1_kit": os.path.join("probes", "2026-12-02_fitrev1_kit"),
    "under_the_rule": os.path.join("probes", "2026-12-04_twelve_parameters_under_the_rule"),
    "phi_rows": os.path.join("probes", "2026-12-04_phi_rows_in_the_joint_fit"),
    # inputs of the network route (otus_analysis.network; probes of 2026-12-03 and 2026-12-04)
    "phi_map": os.path.join("probes", "2026-12-03_phi_map"),
    "phi_binning": os.path.join("probes", "2026-12-03_phi_binning"),
    "network_joint": os.path.join("probes", "2026-12-03_network_joint"),
    "heldout_interpolation": os.path.join("probes", "2026-12-03_heldout_interpolation"),
    "scale_prior": os.path.join("probes", "2026-12-04_scale_prior"),
    "direction_term": os.path.join("probes", "2026-12-04_network_step2_direction_term"),
    "fullsim_direction": os.path.join("probes", "2026-12-04_fullsim_direction_curvature"),
    "network_interpolation": os.path.join("probes", "2026-12-04_network_interpolation"),
    # data outside the repository (on D: since M4, 2026-12-08: "数据全放D盘")
    "d_data": "D:/otus_program_data",
    "d_opendata": "D:/cms_opendata",
    "phi_network_cache": "D:/otus_program_data/probe_cache/phi_network_2026-12-03",
    "interpolation_cache": "D:/otus_program_data/probe_cache/network_interpolation_2026-12-04",
}


def loc(name, *parts):
    """Absolute path of a registered location, optionally joined with relative parts."""
    if name not in _REG:
        raise KeyError("unknown location {!r}; registered: {}".format(name, ", ".join(sorted(_REG))))
    base = _REG[name]
    base = base if os.path.isabs(base) else os.path.join(ROOT, base)
    return os.path.normpath(os.path.join(base, *parts))


def names():
    return sorted(_REG)


def check(which=None):
    """{name: {"path", "exists"}} for the listed (default: all) registered locations."""
    out = {}
    for name in (which or names()):
        p = loc(name)
        out[name] = {"path": p, "exists": bool(os.path.exists(p))}
    return out


def rel(path):
    """A path relative to ROOT when it is inside the repository (for records), else the absolute path."""
    p = os.path.normpath(os.path.abspath(path))
    try:
        r = os.path.relpath(p, ROOT)
    except ValueError:              # another drive on Windows
        return p.replace("\\", "/")
    return (p if r.startswith("..") else r).replace("\\", "/")
