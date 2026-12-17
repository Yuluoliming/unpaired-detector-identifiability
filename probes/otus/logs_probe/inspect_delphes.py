import h5py, numpy as np, sys
p = r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/pilot_delphes/paired/delphes_pilot_pairs.h5"
with h5py.File(p, "r") as f:
    def walk(name, obj):
        if isinstance(obj, h5py.Dataset):
            print("DS", name, obj.shape, obj.dtype)
        else:
            print("GRP", name)
    f.visititems(walk)
    print("ATTRS", dict(f.attrs))
