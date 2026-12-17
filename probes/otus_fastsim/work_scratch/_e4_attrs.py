
import json, numpy as np, h5py
base = r"C:\Users\AhrixMarin\Desktop"
p1 = base + r"\otus\data\upsilon_prior_continuumReweighted.hdf5"
p2 = base + r"\otus\data\cms_upsilon_mumu_mg5py8_ckkwl_8tev_inclusive_0j1j_fiducial_8p5_11p5_1M.hdf5"
for p in (p1,p2):
    with h5py.File(p,"r") as f:
        at = dict(f.attrs)
        cid = f["FDL/component_id"][:]
    print("=== ", p.split("\\")[-1])
    print(" bincount:", np.bincount(cid).tolist())
    print(" attr component_counts:", at.get("component_counts"))
    for k in ("production_timestamp","source_files","input_files","mass_window_GeV","event_level","composition_scope","weights","weight_column","pythia_settings","shower_settings","generation_cuts"):
        if k in at: print("  ", k, "=", str(at[k])[:300])
    print("  attrs keys:", sorted(at.keys()))
