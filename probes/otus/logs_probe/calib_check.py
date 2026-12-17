import h5py, numpy as np
cal = r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/pilot_delphes/calibration/delphes_pairs_calib.h5"
pilot = r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/pilot_delphes/paired/delphes_pilot_pairs.h5"
with h5py.File(cal, "r") as c, h5py.File(pilot, "r") as p:
    print("attrs:", {k: c.attrs[k] for k in ("schema_version","created_utc","split_seed") if k in c.attrs})
    for s in ("jpsi","upsilon1s","z"):
        g = c[s]
        tr, rc, st, sp, ri = g["truth"][:], g["reco"][:], g["match_status"][:], g["split"][:], g["row_index"][:]
        matched = (st == 0)
        print(s, "n", len(tr), "matched", int(matched.sum()),
              "splits", {int(k): int((sp==k).sum()) for k in np.unique(sp)},
              "matched&train", int(((st==0)&(sp==0)).sum()),
              "finite reco", bool(np.isfinite(rc[matched]).all()))
        prow = p[s]["row_index"][:]
        print("   row_index overlap with pilot:", len(set(ri.tolist()) & set(prow.tolist())))
        print("   prior:", g.attrs.get("prior_path"), "card_sha:", str(g.attrs.get("card_sha256"))[:12])
