import h5py, numpy as np, os
base = r"D:\otus_program_data\otus\data"
files = [
 "upsilon_prior_continuumReweighted.hdf5",
 "cms_upsilon_mumu_mg5py8_ckkwl_8tev_inclusive_0j1j_fiducial_8p5_11p5_1M.hdf5",
 "cms_jpsi_mumu_mg5py8_ckkwl_8tev_inclusive_0j1j_fiducial_3p0369_3p1569_1M_reweighted.hdf5",
 "upsilon_unified_bare_tms10.hdf5",
 "z_unified_bare_tms22p8.hdf5",
 "cms_dymumu_mg5py8_ckkwl_8tev_inclusive_0j1j_fiducial_70_110_1M.hdf5",
]
for f in files:
    p = os.path.join(base, f)
    if not os.path.exists(p):
        print("MISSING", f); continue
    print("=" * 20, f, os.path.getsize(p))
    with h5py.File(p, "r") as h:
        def walk(name, obj):
            if isinstance(obj, h5py.Dataset):
                print(f"  DS {name:30s} shape={obj.shape} dtype={obj.dtype}")
            else:
                print(f"  GRP {name}")
        h.visititems(walk)
        print("  attrs:", dict(h.attrs))
