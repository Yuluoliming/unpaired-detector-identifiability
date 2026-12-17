# -*- coding: utf-8 -*-
import h5py, json, sys, os

paths = [
 r"D:\otus_program_data\otus\data\upsilon_prior_continuumReweighted.hdf5",
 r"D:\otus_program_data\otus\data\cms_upsilon_mumu_mg5py8_ckkwl_8tev_inclusive_0j1j_fiducial_8p5_11p5_1M.hdf5",
 r"D:\otus_program_data\otus\data\cms_jpsi_mumu_mg5py8_ckkwl_8tev_inclusive_0j1j_fiducial_3p0369_3p1569_1M_reweighted.hdf5",
]
for p in paths:
    print("="*100)
    print("FILE:", p, os.path.getsize(p), "bytes")
    with h5py.File(p, "r") as f:
        def show(name, obj):
            if isinstance(obj, h5py.Dataset):
                print(f"  DS {name}: shape={obj.shape} dtype={obj.dtype}")
            else:
                print(f"  GRP {name}")
        f.visititems(show)
        print("  ROOT ATTRS:")
        for k, v in f.attrs.items():
            s = str(v)
            print(f"    [{k}] = {s}")
        # counts per component if present
        for ds in ("component_id", "component", "weights", "weight", "event_weight", "w"):
            if ds in f:
                import numpy as np
                d = f[ds][:]
                print(f"  -- {ds}: shape={d.shape} dtype={d.dtype}")
                if ds.startswith("component"):
                    u, c = np.unique(d, return_counts=True)
                    print("     unique/counts:", list(zip(u.tolist(), c.tolist())))
                else:
                    print(f"     min={float(np.min(d)):.6g} max={float(np.max(d)):.6g} sum={float(np.sum(d)):.6g}")
        print("  DATASETS at root:", list(f.keys()))
