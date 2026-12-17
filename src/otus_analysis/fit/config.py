# -*- coding: utf-8 -*-
"""otus_analysis.fit.config -- every switch of the data-stage twelve-parameter fit, written down once.

Does: describes one fit configuration as a plain record (FitConfig) and keeps the named presets that reproduce the
fits stored by the probes of 2026-11-29 to 2026-12-04.  Before this module the same switches lived in module globals
of ten probe modules that patched each other at import (kfit, kbase, kbase1, kcharge, jointrefit, modelcov, rebuild2,
fitv2, fitv3, fitv4: "one configuration per process").  The map from those switches to the fields here:

    field              was                                                     values
    layer              kfit.LAYER, bg_fitlayer.OUTN/OUTJ (fitv4.configure)      folder with bg_fitlayer_*.{npz,json}, cache.npz
    z_table            kfit.model (kbackend_theta0 + ktheta_full) or            (moments json, derivatives json)
                       rebuild2.model (ZDIR/zt_theta0 + zt_ktheta)
    j_table            env KF_J_MODEL (read by kfit.model)                     one json with "theta0" and "d"
    theta_ref          fitv3.THETA_REF (absent before version 3)               "zero" or "tables" (the tables' own point)
    prior_copies       kbase.r_of's ctx["prior_once"]                          2 (kbase, 2026-11-30) or 1
    mean_floor         kfit.MEAN_FLOOR                                         ((res, GeV), ...)
    charge             kcharge.MODE / TABLE                                    "constant" (Q2 = 0.01) or "measured"
    rho                modelcov.SW["rho"], RHO                                 the template's dispersion in the pass-two
                                                                               control denominators (deviation D3)
    terms_j, terms_z   modelcov.SW["model"], MTAB (model_cov, rebuild2.z_cov)  the model's own errors in the window rows
    j_extras, z_extras modelcov.EXTRA, rebuild2.ZEX                            sampling errors and even/odd tables
    w1, w2             modelcov.W1, W2 (read once, from the tables of 12-03)   the J/psi weight-choice term
    quadratic          fitv4.install_quadratic                                 tp_quad json, or ""
    hold_cs            fitv4.hold_cs (env TP_HOLD_CS)                          c, s held at the expansion point
    z_control_shares   fitv4.install_z_control_shares (env TP_ZFC)             npz, or ""
    solver             kbase.gn or tp_lm.gn_lm (env TP_SOLVER)                 "gn" or "lm"
    n_freeze           fitv2.fit's n_freeze (kbase, kbase1: one freeze)        None = to the fixed point, or k
    tol, tol_freeze    kbase1.TOL (kbase: 1e-2), fitv2.fit                     of an error
    start, start_mode, start_z   kbase*.main, fitv4.start                      "par": the start file's "par";
                                                                               "theta_z_layer": its "theta", start_z's
                                                                               Z block and the layer's own J/psi fit
Reads: the stored kbase4_*.json when presets() is called (their "configuration" names the inputs).  Writes: nothing.
"""
import dataclasses
import json
import os

from .. import paths


@dataclasses.dataclass(frozen=True)
class FitConfig:
    name: str
    layer: str
    z_table: tuple
    j_table: str
    theta_ref: str = "zero"
    prior_copies: int = 1
    mean_floor: tuple = (("Z", 0.0), ("J", 0.0))
    charge: str = "constant"
    rho: bool = False
    terms_j: tuple = ()
    terms_z: bool = False
    j_extras: str = ""
    z_extras: str = ""
    w1: str = ""
    w2: str = ""
    quadratic: str = ""
    hold_cs: bool = False
    z_control_shares: str = ""
    solver: str = "gn"
    n_freeze: object = None
    tol: float = 1e-4
    tol_freeze: float = 1e-3
    max_freeze: int = 12
    start: str = ""
    start_mode: str = "par"
    start_z: str = ""
    record: str = ""
    record_chi2_key: str = "chi2"

    def files(self):
        """{role: path} of every input this configuration reads (for the dry run and the record)."""
        out = {"layer arrays": os.path.join(self.layer, "bg_fitlayer_arrays.npz"),
               "layer fits": os.path.join(self.layer, "bg_fitlayer.json"),
               "layer cache": os.path.join(self.layer, "cache.npz"),
               "Z moments": self.z_table[0], "Z derivatives": self.z_table[1], "J table": self.j_table}
        for role, p in (("J extras", self.j_extras), ("Z extras", self.z_extras), ("J weight W1", self.w1),
                        ("J weight W2", self.w2), ("quadratic form", self.quadratic),
                        ("Z control shares", self.z_control_shares), ("start", self.start),
                        ("start Z block", self.start_z), ("record", self.record)):
            if p:
                out[role] = p
        return out

    def as_record(self):
        d = dataclasses.asdict(self)
        return {k: (paths.rel(v) if isinstance(v, str) and os.path.isabs(v) else v) for k, v in d.items()}


MEAN_FLOOR_MEASURED = (("Z", 0.09066), ("J", 0.00267))
J_TERMS = ("sampling", "derivative", "weight")
KBASE4_FOLDER = "under_the_rule"


def _old_tables():
    return dict(z_table=(paths.loc("fit_library", "kbackend_theta0.json"), paths.loc("fit_library", "ktheta_full.json")),
                j_table=paths.loc("fit_library", "ktheta_v5_J_jpg2full_full.json"))


def _version2():
    return dict(charge="measured", rho=True, terms_j=J_TERMS, terms_z=True,
                w1=paths.loc("jtc_tables", "jtc_table.json"), w2=paths.loc("jtc_tables", "jtc_w2_base.json"))


def _tables(jdir, zdir):
    return dict(j_table=os.path.join(jdir, "jtc_table.json"), j_extras=os.path.join(jdir, "jtc_extras.json"),
                z_table=(os.path.join(zdir, "zt_theta0.json"), os.path.join(zdir, "zt_ktheta.json")),
                z_extras=os.path.join(zdir, "zt_extras.json"))


def presets():
    """{name: FitConfig} of the stored baselines; each one's record file is named in `record`."""
    lay = paths.loc("bg_layer")
    kjoint = paths.loc("fit_library", "kjoint.json")
    out = {}
    # 2026-11-30: the joint two-pass baseline with the prior counted twice (kbase.py); 2026-12-02: once (kbase1.py)
    for name, copies, tol in (("kbase", 2, 1e-2), ("kbase1", 1, 1e-4)):
        out[name] = FitConfig(name=name, layer=lay, prior_copies=copies, mean_floor=MEAN_FLOOR_MEASURED, n_freeze=1,
                              tol=tol, start=kjoint, record=paths.loc("fit_library", name + ".json"),
                              record_chi2_key="chi2_pass2", **_old_tables())
    # 2026-12-03: version 2 (fitv2.py, kbase2.py), the fixed point of the freeze cycle
    out["kbase2"] = FitConfig(name="kbase2", layer=lay, start=kjoint, record=paths.loc("fit_v2", "kbase2.json"),
                              **_tables(paths.loc("jtc_tables"), paths.loc("z_table_weighted")), **_version2())
    # 2026-12-03: version 3 (fitv3.py, kbase3.py), the tables expanded at kbase2's solution
    out["kbase3"] = FitConfig(name="kbase3", layer=lay, theta_ref="tables", start=paths.loc("fit_v2", "kbase2.json"),
                              record=paths.loc("fit_v2", "kbase3.json"),
                              **_tables(paths.loc("tables_at_solution"), paths.loc("tables_at_solution")), **_version2())
    # 2026-12-04: version 4 (fitv4.py, kbase4.py), one preset per stored kbase4*.json that names its configuration
    folder = paths.loc(KBASE4_FOLDER)
    if os.path.isdir(folder):
        for fn in sorted(os.listdir(folder)):
            if fn.startswith("kbase4") and fn.endswith(".json"):
                cfg = from_stored(os.path.join(folder, fn))
                if cfg is not None:
                    out[cfg.name] = cfg
    return out


def from_stored(path):
    """The FitConfig of a stored kbase4*.json: its "configuration", "solver", "c_s_held_at_the_expansion_point" and
    "start" (kbase4.py's rules: V0 starts at kbase3's "par"; the others at kbase3's theta and Z block, or the theta
    of the file named in "start", with the J/psi block from the layer's own fit).  None if the file is not one."""
    with open(path, encoding="utf-8") as fh:
        blob = json.load(fh)
    c = blob.get("configuration")
    if not isinstance(c, dict) or "layer" not in c or "J_table" not in c:
        return None
    name = os.path.splitext(os.path.basename(path))[0]
    kb3 = paths.loc("fit_v2", "kbase3.json")
    if name.startswith("kbase4_V0"):
        start = dict(start=kb3, start_mode="par")
    else:
        st = blob.get("start") or "kbase3"
        theta_file = kb3 if st == "kbase3" else paths.loc(KBASE4_FOLDER, st)
        start = dict(start=theta_file, start_mode="theta_z_layer", start_z=kb3)
    return FitConfig(name=name, layer=c["layer"], theta_ref="tables", quadratic=c.get("quadratic") or "",
                     z_control_shares=c.get("z_control_shares") or "",
                     hold_cs=bool(blob.get("c_s_held_at_the_expansion_point")),
                     solver=blob.get("solver") or "gn", record=path,
                     **start, **_tables(c["J_table"], c["Z_table"]), **_version2())


ANCHORS = ("kbase", "kbase1", "kbase2", "kbase3", "kbase4_V0", "kbase4_Vzh_zc", "kbase4_Vq_lm_zc", "kbase4")
