import h5py, json, glob, os
files = {
 "A": r"D:\otus_program_data\otus\data\upsilon_prior_continuumReweighted.hdf5",
 "B": r"D:\otus_program_data\otus\data\cms_upsilon_mumu_mg5py8_ckkwl_8tev_inclusive_0j1j_fiducial_8p5_11p5_1M.hdf5",
 "C": r"D:\otus_program_data\otus\data\cms_jpsi_mumu_mg5py8_ckkwl_8tev_inclusive_0j1j_fiducial_3p0369_3p1569_1M_reweighted.hdf5",
}
out = {}
for k, p in files.items():
    with h5py.File(p, "r") as f:
        out[k] = {kk: (vv.decode() if isinstance(vv, bytes) else (vv.tolist() if hasattr(vv, "tolist") else vv)) for kk, vv in f.attrs.items()}
        out[k]["__datasets__"] = sorted(f["FDL"].keys()) if "FDL" in f else []
with open("C:/Users/AhrixMarin/Desktop/otus_program/probes/otus_fastsim/work_scratch/t4c_k7_attrs.json", "w", encoding="utf-8") as fh:
    json.dump(out, fh, indent=1, ensure_ascii=False, default=str)
print("A attrs", len(out["A"]), "B attrs", len(out["B"]), "C attrs", len(out["C"]))
print("A keys", sorted(out["A"].keys()))
print("diff A-B", sorted(set(out["A"]) ^ set(out["B"])))
print("C keys", sorted(out["C"].keys()))
