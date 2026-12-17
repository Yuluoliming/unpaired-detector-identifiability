import os, json, time
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np
from common import mass2, OUT

t0 = time.time()
DIR = "D:/otus_program_data/otus_fastsim/datasets/sim12353_muons_v1/"
names = ["event_index", "muon_index", "nMuon", "gen_pt", "gen_eta", "gen_phi", "gen_charge", "reco_pt", "reco_eta", "reco_phi", "reco_charge", "dxy", "dxyErr"]
cols = {n: [] for n in names}
first_last = []
tot_rows = 0
for i in range(8):
    z = np.load(DIR + "part-%04d.npz" % i)
    ev = z["event_index"]
    first_last.append((int(ev[0]), int(ev[-1]), len(ev)))
    assert (np.diff(ev.astype(np.int64)) >= 0).all()
    tot_rows += len(ev)
    k = (z["nMuon"] == 2) & (z["reco_pt"].astype(np.float64) > 3.5) & (np.abs(z["reco_eta"].astype(np.float64)) < 2.4) & (z["reco_charge"] != 0)
    for n in names:
        cols[n].append(z[n][k])
    if i == 0:
        dts = {n: str(z[n].dtype) for n in names}
    # consecutive-shard info for check 6
    cols.setdefault("_ev_%d" % i, None)
    cols["_ev_%d" % i] = ev
    print("shard", i, len(ev), int(k.sum()), "%.0fs" % (time.time() - t0), flush=True)
nconsec = 0
cons_info = []
for k in range(7):
    if first_last[k + 1][0] == first_last[k][1]:
        nconsec += 1
        e = first_last[k][1]
        a = cols["_ev_%d" % k]; b = cols["_ev_%d" % (k + 1)]
        cons_info.append(dict(shard_pair=[k, k + 1], event_index=e, rows_in_first=int((a == e).sum()), rows_in_second=int((b == e).sum())))
event_key = np.concatenate([cols["event_index"][i].astype(np.int64) + np.int64(i) * (2 ** 40) for i in range(8)])
C = {n: np.concatenate(cols[n]) for n in names}
order = np.lexsort((C["muon_index"], event_key))
ek = event_key[order]
C = {n: C[n][order] for n in names}
# groups of equal key
brk = np.concatenate([[True], ek[1:] != ek[:-1]])
starts = np.nonzero(brk)[0]
sizes = np.diff(np.concatenate([starts, [len(ek)]]))
g2 = starts[sizes == 2]
a, b = g2, g2 + 1
qa, qb = C["reco_charge"][a].astype(np.int64), C["reco_charge"][b].astype(np.int64)
opp = qa * qb < 0
a, b = a[opp], b[opp]
n_opp = int(len(a))
ap = C["reco_charge"][a] > 0
pos = np.where(ap, a, b); neg = np.where(ap, b, a)
F = lambda n, i: C[n][i].astype(np.float64)
mgen = mass2(F("gen_pt", pos), F("gen_eta", pos), F("gen_phi", pos), F("gen_pt", neg), F("gen_eta", neg), F("gen_phi", neg))
sel = (mgen >= 60) & (mgen < 120) & (C["gen_charge"][pos] > 0) & (C["gen_charge"][neg] < 0)
pos, neg, mgen = pos[sel], neg[sel], mgen[sel]
npairs = int(len(pos))
ETA = np.linspace(-2.4, 2.4, 49)
PT = np.array([3.5, 6.0, 8.0, 10.0, 13.0, 16.0, 20.0, 25.0, 30.0, 35.0, 40.0, 45.0, 50.0, 60.0, 80.0, 1e9])
binof = lambda v, E: np.clip(np.searchsorted(E, v, side="right") - 1, 0, len(E) - 2)
n_all = np.zeros((2, 48, 15)); n_ok = np.zeros((2, 48, 15))
for c, idx in ((1, pos), (0, neg)):
    ie = binof(F("gen_eta", idx), ETA); ip = binof(F("gen_pt", idx), PT)
    dxy = C["dxy"][idx]; er = C["dxyErr"][idx]
    ok = (np.abs(dxy) < 50) & (er > 0) & (er < 10)
    flat = ie * 15 + ip
    n_all[c] = np.bincount(flat, minlength=720).reshape(48, 15)
    n_ok[c] = np.bincount(flat[ok], minlength=720).reshape(48, 15)
both_all = n_all[0] + n_all[1]; both_ok = n_ok[0] + n_ok[1]
row_all = both_all.sum(1); row_ok = both_ok.sum(1)
p = np.zeros((2, 48, 15)); level = np.zeros((2, 48, 15), dtype=np.int64)
for c in (0, 1):
    own = n_all[c] >= 400
    mid = (~own) & (both_all >= 400)
    pown = n_ok[c] / np.maximum(n_all[c], 1)
    pmid = both_ok / np.maximum(both_all, 1)
    plow = np.broadcast_to((row_ok / np.maximum(row_all, 1))[:, None], (48, 15))
    p[c] = np.where(own, pown, np.where(mid, pmid, plow))
    level[c] = np.where(own, 0, np.where(mid, 1, 2))
np.savez(OUT + "D_gt_pass_map.npz", p=p, n_all=n_all, n_ok=n_ok, level=level, eta_edges=ETA, pt_edges=PT)
cnt = dict(opposite_charge_pairs_of_two_row_events=n_opp, pairs_selected=npairs, event_indices_present_in_two_consecutive_parts=nconsec)
json.dump(cnt, open(OUT + "D_counts.json", "w"))

ch = {}
ch["1"] = dict(ok_le_all=bool((n_ok >= 0).all() and (n_ok <= n_all).all()), sum_eq_2pairs=bool(n_all.sum() == 2 * npairs), n_all_sum=float(n_all.sum()),
               charge_sums_equal=bool(n_all[1].sum() == n_all[0].sum()))
ch["2"] = dict(p_in_01=bool((p >= 0).all() and (p <= 1).all()))
l0 = level == 0
ch["2"]["level0"] = bool((n_all[l0] >= 400).all() and (p[l0] == (n_ok[l0] / n_all[l0])).all())
l1 = level == 1
ba = np.broadcast_to(both_all, (2, 48, 15))
ch["2"]["level1"] = bool((n_all[l1] < 400).all() and (ba[l1] >= 400).all() and (p[0][level[0] == 1][:0].size == 0))
both1 = (level[0] == 1) & (level[1] == 1)
ch["2"]["level1_p0_eq_p1_where_both_level1"] = bool((p[0][both1] == p[1][both1]).all())
ch["2"]["level1_p0_eq_p1_all"] = bool(all(p[0][i, j] == p[1][i, j] for i in range(48) for j in range(15) if level[0, i, j] == 1 and level[1, i, j] == 1))
l2 = level == 2
ch["2"]["level2_bothall_lt_400"] = bool((ba[l2] < 400).all())
rows_l2_ok = True
for ie_ in range(48):
    vals = p[:, ie_, :][l2[:, ie_, :]]
    if len(vals) and not (vals == vals[0]).all():
        rows_l2_ok = False
ch["2"]["level2_p_constant_per_eta_row"] = rows_l2_ok
ch["3"] = dict(counts=[int((level == l).sum()) for l in (0, 1, 2)], total=int(level.size))
ch["4"] = dict(mgen_in_range=bool(((mgen >= 60) & (mgen < 120)).all()))
mr = mass2(F("reco_pt", pos), F("reco_eta", pos), F("reco_phi", pos), F("reco_pt", neg), F("reco_eta", neg), F("reco_phi", neg))
ch["4"]["frac_reco_mass_40_140"] = float(((mr >= 40) & (mr <= 140)).mean())
ch["5"] = n_opp >= npairs
ch["6"] = cons_info
ch["extra"] = dict(total_rows=tot_rows, first_last_rows=first_last, dtypes=dts, level_mid_p_mismatch_between_charges=int(((level[0] == 1) & (level[1] != 1)).sum()))
json.dump(ch, open(OUT + "X_D_checks.json", "w"), indent=1)
print(json.dumps(cnt)); print(json.dumps(ch, indent=1)); print("D wall %.0fs" % (time.time() - t0))
