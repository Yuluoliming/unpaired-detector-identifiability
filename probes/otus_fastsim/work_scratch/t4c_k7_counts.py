# -*- coding: utf-8 -*-
import h5py, numpy as np

paths = [
 ("upsilon_reweighted", r"D:\otus_program_data\otus\data\upsilon_prior_continuumReweighted.hdf5"),
 ("upsilon_1M", r"D:\otus_program_data\otus\data\cms_upsilon_mumu_mg5py8_ckkwl_8tev_inclusive_0j1j_fiducial_8p5_11p5_1M.hdf5"),
 ("jpsi_reweighted", r"D:\otus_program_data\otus\data\cms_jpsi_mumu_mg5py8_ckkwl_8tev_inclusive_0j1j_fiducial_3p0369_3p1569_1M_reweighted.hdf5"),
]
for tag, p in paths:
    with h5py.File(p, "r") as f:
        d = f["FDL/component_id"][:]
        u, c = np.unique(d, return_counts=True)
        print(tag, "total", d.shape[0])
        print("  actual:", dict(zip([int(x) for x in u], [int(x) for x in c])))
        print("  attrs  :", str(f.attrs.get("component_counts")), str(f.attrs.get("component_id_mapping")))
