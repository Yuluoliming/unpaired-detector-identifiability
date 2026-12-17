# -*- coding: utf-8 -*-
"""T4 E3 probe: composition of the evt_gen_category buckets in record 12353.

Read-only scan of the first N events (default 500k).  Documents what the literal
task-book category rule selects in this reduced sample, in particular what the
'other' bucket contains.  Writes
work/datasets/sim12353_muons_v1/gen_category_probe.json.
"""
import collections
import datetime
import json
import os
import sys
import time

import awkward as ak
import numpy as np

import t3_common as C
import t3_v7 as V7
import t4_e3 as E3

N_EVENTS = int(sys.argv[1]) if len(sys.argv) > 1 else 500_000
OUT = os.path.join(C.ROOT_DIR, "work", "datasets", E3.DATASET,
                   "gen_category_probe.json")

per_cat = collections.defaultdict(lambda: {
    "n_events": 0, "ngen": collections.Counter(),
    "pdg_status": collections.Counter(),
})
cat_counter = collections.Counter()
status_hist = {"tau": collections.Counter(), "electron": collections.Counter(),
               "muon": collections.Counter()}
diag_sum = collections.Counter()
pairing = collections.Counter()

nev_total = 0
t0 = time.time()
for arr in C.iter_mc(V7.BRANCHES, step=250_000, entry_stop=N_EVENTS):
    nev = len(arr)
    nev_total += nev
    gen = {b: V7.flat(arr, b) for b in V7.GEN_BRANCHES}
    gen_cnt = np.asarray(ak.num(arr["GenPart_pt"], axis=1))
    ev_per_gen = np.repeat(np.arange(nev, dtype=np.int64), gen_cnt)
    pdg = gen["GenPart_pdgId"].astype(np.int32)
    st = gen["GenPart_status"].astype(np.int64)
    cat, diag = E3.categories_of_chunk(pdg, st, ev_per_gen, nev)
    cat_counter.update(cat.tolist())
    for kk in ("n_events_tau_any", "n_events_tau_status2",
               "n_events_tautau_lost_if_status2_required",
               "n_events_category_changed_if_ee_any_status"):
        diag_sum[kk] += int(diag[kk])
    for kk, name in (("tau_status_hist", "tau"), ("e_status_hist", "electron")):
        for i, c in E3._hist_to_dict(diag[kk]).items():
            status_hist[name][int(i)] += int(c)
    abs_pdg = np.abs(pdg)
    if (abs_pdg == 13).any():
        for k, v in zip(*np.unique(st[abs_pdg == 13], return_counts=True)):
            status_hist["muon"][int(k)] += int(v)
    has_mu_p = E3.has_any(pdg == 13, ev_per_gen, nev)
    has_mu_m = E3.has_any(pdg == -13, ev_per_gen, nev)
    has_e_p = E3.has_any(pdg == 11, ev_per_gen, nev)
    has_e_m = E3.has_any(pdg == -11, ev_per_gen, nev)
    has_tau = E3.has_any(abs_pdg == 15, ev_per_gen, nev)
    pairing["mu_pair_any_status"] += int((has_mu_p & has_mu_m).sum())
    pairing["e_pair_any_status"] += int((has_e_p & has_e_m).sum())
    pairing["tau_any_status"] += int(has_tau.sum())
    pairing["only_mu_plus"] += int((has_mu_p & ~has_mu_m).sum())
    pairing["only_mu_minus"] += int((has_mu_m & ~has_mu_p).sum())
    pairing["no_mu_at_all"] += int((~has_mu_p & ~has_mu_m).sum())
    for c in range(4):
        m = cat == c
        if not m.any():
            continue
        d = per_cat[c]
        d["n_events"] += int(m.sum())
        for cnt, k in zip(*np.unique(gen_cnt[m], return_counts=True)):
            d["ngen"][int(cnt)] += int(k)
        ev_mask = np.zeros(nev, dtype=bool)
        ev_mask[m] = True
        pm = ev_mask[ev_per_gen]
        if pm.any():
            for (p, s), cnt in zip(*np.unique(np.stack([pdg[pm], st[pm]], 1),
                                              axis=0, return_counts=True)):
                d["pdg_status"][(int(p), int(s))] += int(cnt)

out = {
    "task": "T4 E3 diagnostic probe: composition of evt_gen_category",
    "generated_by": "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/t4_e3_probe_cat.py",
    "generated_at_utc": datetime.datetime.now(datetime.timezone.utc)
    .isoformat(timespec="seconds"),
    "source": {"path": C.MC, "tree": "Events",
               "n_events_probed": int(nev_total),
               "note": "first N events only; the category rule is identical to "
                       "t4_e3.categories_of_chunk (golden_values.json holds the "
                       "full-sample category counts)"},
    "category_events": {E3.CAT_NAMES[k]: int(v)
                        for k, v in sorted(cat_counter.items())},
    "category_fraction": {E3.CAT_NAMES[k]: float(v) / nev_total
                          for k, v in sorted(cat_counter.items())},
    "genpart_status_histogram": {k: {str(i): int(c) for i, c in sorted(v.items())}
                                 for k, v in status_hist.items()},
    "pairing_any_status": dict(sorted(pairing.items())),
    "diagnostics_recomputed": dict(sorted(diag_sum.items())),
    "by_category": {
        E3.CAT_NAMES[c]: {
            "n_events": int(per_cat[c]["n_events"]),
            "n_genpart_histogram": {str(k): int(v) for k, v in
                                    sorted(per_cat[c]["ngen"].items())},
            "top_pdgid_status_entries": [
                {"pdg_id": int(p), "status": int(s), "entries": int(n)}
                for (p, s), n in sorted(per_cat[c]["pdg_status"].items(),
                                        key=lambda kv: -kv[1])[:12]],
        } for c in range(4)
    },
    "n_wall_s": round(time.time() - t0, 3),
}
os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w", encoding="utf-8") as fh:
    json.dump(out, fh, ensure_ascii=False, indent=1)
print("events:", nev_total, "->", OUT)
print("categories:", out["category_events"])
print("fractions:", {k: round(v, 5) for k, v in out["category_fraction"].items()})
print("status histograms:", out["genpart_status_histogram"])
print("pairing:", out["pairing_any_status"])
print("diag:", out["diagnostics_recomputed"])
for c in range(4):
    d = out["by_category"][E3.CAT_NAMES[c]]
    print(" ", E3.CAT_NAMES[c], d["n_events"], "nGenPart:", d["n_genpart_histogram"])
