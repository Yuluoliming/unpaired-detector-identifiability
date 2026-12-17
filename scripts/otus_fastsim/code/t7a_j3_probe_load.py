# -*- coding: utf-8 -*-
"""T7a J3 probe: shard keys, load timing, val half sizes."""
import time
import numpy as np

path = r"D:\otus_program_data\otus_fastsim\datasets\sim12353_muons_v1\part-0000.npz"
keys = ["run", "luminosityBlock", "event", "gen_pt", "gen_eta", "gen_phi", "gen_charge",
        "reco_pt", "reco_eta", "reco_phi", "split", "pass_dxy", "muon_index"]
t0 = time.perf_counter()
with np.load(path, allow_pickle=False) as z:
    print("keys:", list(z.keys()))
    data = {k: z[k] for k in keys}
print("load_s", round(time.perf_counter() - t0, 2))
print({k: (v.dtype.str, v.shape) for k, v in data.items()})

ev = data["event"]
sp = data["split"]
mask = sp == 1
print("split1 rows", int(mask.sum()))
print("event%20 values in split1:", np.unique(ev[mask] % 20)[:20])
print("rows by event%20:", {int(v): int((mask & (ev % 20 == v)).sum()) for v in (1, 11)})
print("pass_dxy in split1:", np.bincount(data["pass_dxy"][mask].astype(np.int64)))
# unique event triplets in split1
tri = np.stack([data["run"][mask], data["luminosityBlock"][mask], ev[mask]], axis=1)
uniq, counts = np.unique(tri, axis=0, return_counts=True)
print("unique triplets", uniq.shape[0], "max rows per event", counts.max())
evnum = ev[mask]
uev, ucount = np.unique(evnum, return_counts=True)
print("unique event numbers", uev.size, "event numbers with >1 lumi/run? rows share event number:", int(ucount.sum()))
# conflicts: event numbers mapping to more than one triplet
order = np.lexsort((tri[:, 2], tri[:, 1], tri[:, 0]))
ts = tri[order]
same = (ts[1:, 2] == ts[:-1, 2])
diff_tri = same & ((ts[1:, 0] != ts[:-1, 0]) | (ts[1:, 1] != ts[:-1, 1]))
print("sorted-by-event adjacent pairs with same event but different (run,lumi):", int(diff_tri.sum()))
