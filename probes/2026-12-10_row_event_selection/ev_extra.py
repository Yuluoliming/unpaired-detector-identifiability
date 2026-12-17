# -*- coding: utf-8 -*-
"""S6: per-event description of the X events (nearest extra muon) and PV_npvs of M events in the J window (probe; CPU; data only).
Windows: Z 81<=m<101 (zw mass), J 2.95<=m<3.25 with softer good pT>=8, harder>=13 (dc mass); opposite-sign good pair.
usage: python -B ev_extra.py <B|C> [smoke]"""
import json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
from ev_extract import *  # noqa  (FILES, mass_dc, mass_zw, G, np, ak, uproot)

PM = ("Muon_pt", "Muon_eta", "Muon_phi", "Muon_charge", "Muon_dxy", "Muon_dxyErr")


def main():
    tag = sys.argv[1]; smoke = len(sys.argv) > 2 and sys.argv[2] == "smoke"
    out = "D:/otus_program_data/probe_cache/event_selection_2026-12-10" + ("_smoke" if smoke else "")
    os.makedirs(out, exist_ok=True)
    t0 = time.time(); ex = ThreadPoolExecutor(8)
    tree = uproot.open(FILES[tag])["Events"]; n = int(tree.num_entries); stop = min(n, 2_000_000) if smoke else n
    acc, mj = {}, []
    add = lambda k, v: acc.setdefault(k, []).append(v)
    for b, rep in tree.iterate(["nMuon", "PV_npvs"] + list(PM), step_size=1_000_000, entry_stop=stop, library="ak", report=True,
                               decompression_executor=ex, interpretation_executor=ex):
        cnt = ak.to_numpy(b["nMuon"]).astype(np.int64); nev = cnt.size
        flat = {k: ak.to_numpy(ak.flatten(b[k])) for k in PM}
        npv = ak.to_numpy(b["PV_npvs"]); start = int(rep.tree_entry_start)
        ev_id = np.repeat(np.arange(nev), cnt)
        pt, eta, phi = flat["Muon_pt"].astype(np.float64), flat["Muon_eta"].astype(np.float64), flat["Muon_phi"].astype(np.float64)
        ip = G.muon_has_ip(flat["Muon_dxy"], flat["Muon_dxyErr"])
        good = (pt > 3.5) & (np.abs(eta) < 2.4) & (flat["Muon_charge"] != 0) & ip
        ngood = np.bincount(ev_id[good], minlength=nev)
        idx = np.nonzero(good)[0]
        idx = idx[((cnt >= 2) & (ngood == 2))[ev_id[idx]]]
        i1, i2 = idx[0::2], idx[1::2]
        ev = ev_id[i1]; nm = cnt[ev]
        qq = flat["Muon_charge"][i1].astype(np.int64) * flat["Muon_charge"][i2].astype(np.int64)
        p1, p2, a1, a2, c1, c2 = pt[i1], pt[i2], eta[i1], eta[i2], phi[i1], phi[i2]
        steps = (np.minimum(p1, p2) >= 8.0) & (np.maximum(p1, p2) >= 13.0)
        mz, mjp = mass_zw(p1, a1, c1, p2, a2, c2), mass_dc(p1, a1, c1, p2, a2, c2)
        selZ = (qq < 0) & (mz >= 81.0) & (mz < 101.0)
        selJ = (qq < 0) & (mjp >= 2.95) & (mjp < 3.25) & steps
        mj.append(npv[ev][selJ & (nm == 2)].astype(np.int32))
        for r, sel in ((0, selZ & (nm >= 3)), (1, selJ & (nm >= 3))):
            k = np.nonzero(sel)[0]
            if k.size == 0:
                continue
            e = ev[k]
            pos = np.full(nev, -1); pos[e] = np.arange(k.size)
            fm = np.nonzero(pos[ev_id] >= 0)[0]                      # all muons of the selected events
            gi = np.zeros(fm.size, bool); gi[:] = False
            isgood_pair = np.isin(fm, np.concatenate([i1[k], i2[k]]))
            fm = fm[~isgood_pair]                                    # the extra muons
            lk = pos[ev_id[fm]]
            dphi = lambda x, y: (x - y + np.pi) % (2 * np.pi) - np.pi
            d1 = np.hypot(eta[fm] - a1[k][lk], dphi(phi[fm], c1[k][lk])); d2 = np.hypot(eta[fm] - a2[k][lk], dphi(phi[fm], c2[k][lk]))
            dr = np.minimum(d1, d2)
            o = np.lexsort((dr, lk)); lk_s = lk[o]
            first = np.concatenate([[True], lk_s[1:] != lk_s[:-1]])
            sel_x = fm[o][first]; assert lk_s[first].size == k.size and np.all(lk_s[first] == np.arange(k.size))
            add("rng", np.full(k.size, r, np.int8)); add("m", (mz if r == 0 else mjp)[k])
            add("pt1", p1[k]); add("pt2", p2[k]); add("eta1", a1[k]); add("eta2", a2[k])
            add("nextra", (nm[k] - 2).astype(np.int16)); add("dr", dr[o][first]); add("xpt", pt[sel_x]); add("xeta", eta[sel_x])
            add("xip", ip[sel_x]); add("xacc", (pt[sel_x] > 3.5) & (np.abs(eta[sel_x]) < 2.4)); add("npvs", npv[e].astype(np.int32)); add("entry", (start + e).astype(np.int64))
        print("  %s %d/%d %.0f s" % (tag, min(start + nev, stop), stop, time.time() - t0), flush=True)
    arr = {k: np.concatenate(a) for k, a in acc.items()}
    np.savez(os.path.join(out, "Xev_%s.npz" % tag), **arr)
    np.savez(os.path.join(out, "Mj_npvs_%s.npz" % tag), npvs=np.concatenate(mj))
    info = {"tag": tag, "smoke": smoke, "X_selected": {"Z": int((arr["rng"] == 0).sum()), "J": int((arr["rng"] == 1).sum())}, "M_J_events": int(np.concatenate(mj).size), "seconds": time.time() - t0}
    json.dump(info, open(os.path.join(out, "ev_extra_%s.json" % tag), "w"), indent=1); print(json.dumps(info))


if __name__ == "__main__":
    main()
