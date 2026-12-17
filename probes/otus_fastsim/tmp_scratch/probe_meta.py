"""D1 probe: inspect every HDF5/NPZ/CSV container candidate, dump metadata JSON, print compact summary."""
import json, os, sys
from pathlib import Path
import numpy as np

R = {}
def add(key, path, info):
    R[key] = {"path": path, **info}

# ---------- HDF5 ----------
try:
    import h5py
    H5 = [
        ("delphes_pilot_pairs", r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\pilot_delphes\paired\delphes_pilot_pairs.h5"),
        ("delphes_pairs_calib", r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\pilot_delphes\calibration\delphes_pairs_calib.h5"),
        ("DYJetsToLL_pairs_1m", r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\pilot_delphes\opendata\DYJetsToLL_pairs_1m.h5"),
        ("cms7744_reco", r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\pilot_delphes\opendata\cms7744_reco.h5"),
    ]
    for p in sorted(Path(r"D:\otus_program_data\otus\data").glob("*.hdf5")):
        H5.append(("otus_data_" + p.stem, str(p)))
    for p in sorted(Path(r"D:\otus_program_data\otus\data\legacy").glob("*.hdf5")):
        H5.append(("otus_legacy_" + p.stem, str(p)))
    for p in sorted(Path(r"D:\otus_program_data\otus\data\legacy\priors").glob("*.hdf5")):
        H5.append(("otus_legacy_priors_" + p.stem, str(p)))
    for key, path in H5:
        if not os.path.exists(path):
            add(key, path, {"status": "MISSING"}); continue
        d = {"bytes": os.path.getsize(path), "root_attrs": {}, "groups": {}}
        with h5py.File(path, "r") as f:
            for k, v in f.attrs.items():
                try:
                    v = v.decode() if isinstance(v, bytes) else v
                except Exception:
                    v = str(v)
                s = str(v)
                d["root_attrs"][k] = s[:400]
            def walk(name, obj):
                if isinstance(obj, h5py.Group):
                    g = {"attrs": {k: str(v)[:300] for k, v in obj.attrs.items()}}
                    ds = {}
                    for k, v in obj.items():
                        if isinstance(v, h5py.Dataset):
                            ds[k] = {"shape": list(v.shape), "dtype": str(v.dtype)}
                    g["datasets"] = ds
                    d["groups"][name] = g
            f.visititems(walk)
        add(key, path, d)
except ImportError:
    R["_h5py"] = "MISSING"

# ---------- NPZ ----------
NPZ = [
    ("jpsi_reco", r"C:\Users\AhrixMarin\Desktop\otus_rebirth\work\sim\jpsi_reco.npz"),
    ("dimuon_zprior", r"C:\Users\AhrixMarin\Desktop\otus_rebirth\work\zpriors\dimuon_zprior.npz"),
    ("dimuon_pairs_v1_part0000", r"C:\Users\AhrixMarin\Desktop\otus_rebirth\work\datasets\dimuon_pairs_v1\part-0000.npz"),
    ("dimuon_pairs_ss_v1_part0000", r"C:\Users\AhrixMarin\Desktop\otus_rebirth\work\datasets\dimuon_pairs_ss_v1\part-0000.npz"),
]
for p in sorted(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\pilot_delphes\hepmc2").glob("*.npz")):
    NPZ.append(("hepmc2_" + p.stem, str(p)))
for key, path in NPZ:
    if not os.path.exists(path):
        add(key, path, {"status": "MISSING"}); continue
    z = np.load(path, allow_pickle=False)
    add(key, path, {"bytes": os.path.getsize(path),
                    "arrays": {k: {"shape": list(z[k].shape), "dtype": str(z[k].dtype)} for k in z.files}})

# ---------- CSV headers ----------
for p in sorted(Path(r"C:\Users\AhrixMarin\Desktop\otus_rebirth\work\zpriors").glob("*.csv")):
    with open(p, "r", encoding="utf-8", errors="replace") as f:
        head = f.readline().strip()
        second = f.readline().strip()
    add("csv_" + p.stem, str(p), {"bytes": os.path.getsize(p), "header": head, "first_row": second})

(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\probes\otus_fastsim\tmp_scratch\probe_meta.json")).write_text(json.dumps(R, indent=1), encoding="utf-8")

# ---------- compact summary ----------
for k, v in R.items():
    if v.get("status") == "MISSING":
        print(k, "MISSING"); continue
    print(f"== {k}  ({v.get('bytes')} B)")
    if "arrays" in v:
        print("   arrays:", ", ".join(f"{n}{tuple(a['shape'])}:{a['dtype']}" for n, a in list(v["arrays"].items())[:14]))
    if "header" in v:
        print("   header:", v["header"][:160])
    if "groups" in v:
        for gn, g in v["groups"].items():
            ds = g["datasets"]
            print(f"   [{gn}] n_attrs={len(g['attrs'])} fields:", ", ".join(f"{n}{tuple(a['shape'])}" for n, a in list(ds.items())[:12]))
        if v["root_attrs"]:
            print("   root_attrs:", "; ".join(f"{n}={val[:80]}" for n, val in list(v["root_attrs"].items())[:8]))
