# -*- coding: utf-8 -*-
"""T7a J6.4: matching-ambiguity scan on the raw TTbar ROOT file.

For every reco muon that enters the T6/T7a muon dataset (same selection as
code/t4_e3.py: |genPartIdx| valid, |gen_pdgId| == 13, dR(reco, gen) < 0.1,
gen_pt > 3 GeV, |gen_eta| < 2.5) this script asks whether the matched gen muon
has ANOTHER gen muon within dR < 0.1 in the same event.

Pairs are enumerated per event over all |GenPart_pdgId| == 13 entries.  Two
variants are stored:
  * amb_any   -- the other gen muon has any status;
  * amb_final -- the other gen muon has status == 1 (final state).
Pairs closer than dR <= 1e-4 are counted as duplicate copies of the same
particle (NanoAOD stores status-1/status-2 copies) and are NOT treated as a
second muon; their number is reported so the choice is auditable.

The selected-row order is the same as the derived npz row order (same chunking
and selection as code/t7a_derive_full.py), so the cache is aligned index by
index; the analysis step asserts the keys match the npz keys.

Outputs:
  tmp/t7a_j6_cache/amb_12354.npz     -- keys, amb_any, amb_final, min_dR_*;
  verify/T7a/J6_ambiguity_scan.json  -- scan metadata and summary numbers.

Usage:
  py -3.10 code/t7a_j6_scan_ambiguity.py                    # full TTbar file
  py -3.10 code/t7a_j6_scan_ambiguity.py --entry-stop 200000 --out tmp/test.npz
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone

import awkward as ak
import numpy as np
import uproot

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import t3_v7 as V7   # noqa: E402
import t3_common as C  # noqa: E402

DEFAULT_ROOT = os.path.join(ROOT, "data", "mc_raw", "12354", "TTbar.root")
CACHE_DIR = os.path.join(ROOT, "tmp", "t7a_j6_cache")
SCAN_JSON = os.path.join(ROOT, "verify", "T7a", "J6_ambiguity_scan.json")
BRANCHES = ["Muon_pt", "Muon_eta", "Muon_phi", "Muon_charge", "Muon_genPartIdx",
            "GenPart_pt", "GenPart_eta", "GenPart_phi", "GenPart_pdgId",
            "GenPart_status"]
STEP = 1_000_000
DR_OTHER = 0.1
DR_DUP = 1e-4
KEY_STRIDE = 4096


def flat(arr, branch):
    return V7.flat(arr, branch)


def wrap_pi(x):
    return (x + np.pi) % (2.0 * np.pi) - np.pi


def utcnow():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def disp(path):
    """Workspace-relative path when on the same drive, otherwise absolute."""
    try:
        return os.path.relpath(path, ROOT).replace("\\", "/")
    except ValueError:
        return path.replace("\\", "/")


def _finite_percentiles(v):
    v = np.asarray(v, dtype=np.float64)
    if v.size == 0:
        return None
    finite = v[np.isfinite(v)]
    out = {"n_inf": int(v.size - finite.size),
           "inf_fraction": float((v.size - finite.size) / v.size)}
    if finite.size == 0:
        out["percentiles"] = None
        return out
    out["percentiles"] = {str(q): float(np.percentile(finite, q))
                          for q in (1, 5, 25, 50, 75, 95, 99)}
    return out


def save_json(path, doc):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, ensure_ascii=False, indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=DEFAULT_ROOT)
    ap.add_argument("--entry-stop", type=int, default=None)
    ap.add_argument("--out", default=os.path.join(CACHE_DIR, "amb_12354.npz"))
    ap.add_argument("--json", default=SCAN_JSON)
    ap.add_argument("--step", type=int, default=STEP)
    args = ap.parse_args()

    t0 = time.time()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    f = uproot.open(args.root)
    tree = f["Events"]
    num_entries = int(tree.num_entries)
    stop = num_entries if args.entry_stop is None else min(args.entry_stop, num_entries)
    print("file %s  entries %d  scanning %d" % (args.root, num_entries, stop), flush=True)
    print("branches: %s" % ", ".join(BRANCHES), flush=True)

    keys_all = []
    amb_any_all = []
    amb_final_all = []
    min_any_all = []
    min_final_all = []
    counters = {
        "n_events": 0, "n_muon_objects": 0, "n_genpart_objects": 0,
        "n_gen_muon_objects": 0, "n_selected_rows": 0,
        "n_valid_gen_index": 0, "n_abs_pdgid_13": 0, "n_dr_lt_0p1": 0,
        "n_gen_pt_gt_3": 0, "n_gen_abs_eta_lt_2p5": 0,
        "pairs_total": 0, "pairs_dr_lt_0p1": 0, "pairs_dr_le_1e4": 0,
        "pairs_dr_lt_0p1_final": 0,
        "selected_amb_any": 0, "selected_amb_final": 0,
        "n_events_with_two_selected": 0,
    }
    hist_gen_muons = {}
    ev0 = 0
    for arr in tree.iterate(BRANCHES, entry_start=0, entry_stop=stop,
                            step_size=args.step, library="ak"):
        nev = len(arr)
        mu_pt = flat(arr, "Muon_pt")
        mu_eta = flat(arr, "Muon_eta")
        mu_phi = flat(arr, "Muon_phi")
        mu_q = flat(arr, "Muon_charge")
        mu_gidx = flat(arr, "Muon_genPartIdx")
        g_pt = flat(arr, "GenPart_pt")
        g_eta = flat(arr, "GenPart_eta")
        g_phi = flat(arr, "GenPart_phi")
        g_pdg = flat(arr, "GenPart_pdgId")
        g_status = flat(arr, "GenPart_status")
        ev_per_mu = ak.to_numpy(ak.num(arr["Muon_pt"], axis=1)).astype(np.int64)
        ev_per_gen = ak.to_numpy(ak.num(arr["GenPart_pt"], axis=1)).astype(np.int64)
        nmu = mu_pt.size
        ngen = g_pt.size
        counters["n_events"] += nev
        counters["n_muon_objects"] += nmu
        counters["n_genpart_objects"] += ngen

        gen_off = np.repeat(np.cumsum(np.concatenate(([0], ev_per_gen[:-1]))),
                            ev_per_mu)
        valid = (mu_gidx >= 0) & (mu_gidx < np.repeat(ev_per_gen, ev_per_mu))
        gabs = gen_off + np.where(valid, mu_gidx, 0)
        counters["n_valid_gen_index"] += int(valid.sum())
        deta = mu_eta - g_eta[gabs]
        dphi = wrap_pi(mu_phi - g_phi[gabs])
        dR = np.hypot(deta, dphi)
        e2 = valid & (np.abs(g_pdg[gabs]) == 13) & (dR < 0.1)
        counters["n_abs_pdgid_13"] += int((valid & (np.abs(g_pdg[gabs]) == 13)).sum())
        counters["n_dr_lt_0p1"] += int((valid & (dR < 0.1)).sum())
        sel = e2 & (g_pt[gabs] > 3.0) & (np.abs(g_eta[gabs]) < 2.5)
        counters["n_gen_pt_gt_3"] += int((e2 & (g_pt[gabs] > 3.0)).sum())
        counters["n_gen_abs_eta_lt_2p5"] += int(
            (e2 & (g_pt[gabs] > 3.0) & (np.abs(g_eta[gabs]) < 2.5)).sum())
        counters["n_selected_rows"] += int(sel.sum())
        counters["n_events_with_two_selected"] += int(
            (np.bincount(np.repeat(np.arange(nev), ev_per_mu)[sel], minlength=nev) >= 2).sum())

        # ---------------- row keys (must match npz row order) ----------------
        mu_index = np.arange(nmu) - np.repeat(
            np.concatenate(([0], np.cumsum(ev_per_mu)[:-1])), ev_per_mu)
        ev_index = ev0 + np.repeat(np.arange(nev), ev_per_mu)
        keys = ev_index[sel].astype(np.int64) * KEY_STRIDE + mu_index[sel]
        keys_all.append(keys)

        # ---------------- gen muon pair enumeration ----------------
        gmu = np.abs(g_pdg) == 13
        counters["n_gen_muon_objects"] += int(gmu.sum())
        gm_idx = np.nonzero(gmu)[0]
        n_gm = gm_idx.size
        # per-event counts and starts of the gen-muon sublist
        gm_ev = np.repeat(np.arange(nev), ev_per_gen)[gm_idx]
        cnt = np.bincount(gm_ev, minlength=nev)
        for c in np.unique(cnt[cnt > 0]):
            hist_gen_muons[int(c)] = hist_gen_muons.get(int(c), 0) + int((cnt == c).sum())
        starts = np.concatenate(([0], np.cumsum(cnt)[:-1]))
        amb_any = np.zeros(ngen, dtype=bool)
        amb_final = np.zeros(ngen, dtype=bool)
        min_any = np.full(ngen, np.inf, dtype=np.float32)
        min_final = np.full(ngen, np.inf, dtype=np.float32)
        if n_gm:
            local = np.arange(n_gm) - starts[gm_ev]
            maxc = int(cnt.max())
            gm_eta = g_eta[gm_idx]
            gm_phi = g_phi[gm_idx]
            gm_status = g_status[gm_idx]
            final = gm_status == 1
            for d in range(1, maxc):
                ok = local + d < cnt[gm_ev]
                if not ok.any():
                    continue
                i = np.nonzero(ok)[0]
                j = i + d
                counters["pairs_total"] += int(i.size)
                dd = np.hypot(gm_eta[i] - gm_eta[j],
                              wrap_pi(gm_phi[i] - gm_phi[j]))
                hit = dd < DR_OTHER
                counters["pairs_dr_lt_0p1"] += int(hit.sum())
                dup = dd <= DR_DUP
                counters["pairs_dr_le_1e4"] += int(dup.sum())
                hit = hit & ~dup
                if not hit.any():
                    continue
                ii = i[hit]
                jj = j[hit]
                dh = dd[hit]
                gi = gm_idx[ii]
                gj = gm_idx[jj]
                amb_any[gi] = True
                amb_any[gj] = True
                np.minimum.at(min_any, gi, dh.astype(np.float32))
                np.minimum.at(min_any, gj, dh.astype(np.float32))
                # ambiguous for the matched muon only if the *other* one is final
                m1 = final[jj]
                if m1.any():
                    counters["pairs_dr_lt_0p1_final"] += int(m1.sum())
                    np.minimum.at(min_final, gi[m1], dh[m1].astype(np.float32))
                    amb_final[gi[m1]] = True
                m2 = final[ii]
                if m2.any():
                    counters["pairs_dr_lt_0p1_final"] += int(m2.sum())
                    np.minimum.at(min_final, gj[m2], dh[m2].astype(np.float32))
                    amb_final[gj[m2]] = True

        a_any = amb_any[gabs[sel]]
        a_fin = amb_final[gabs[sel]]
        counters["selected_amb_any"] += int(a_any.sum())
        counters["selected_amb_final"] += int(a_fin.sum())
        amb_any_all.append(a_any)
        amb_final_all.append(a_fin)
        min_any_all.append(min_any[gabs[sel]])
        min_final_all.append(min_final[gabs[sel]])
        ev0 += nev
        if (ev0 // args.step) % 2 == 0:
            print("  %d / %d events, %d rows, %.0f s"
                  % (ev0, stop, counters["n_selected_rows"], time.time() - t0),
                  flush=True)
    assert ev0 == stop, (ev0, stop)
    keys = np.concatenate(keys_all) if keys_all else np.empty(0, np.int64)
    np.savez(args.out,
             keys=keys,
             amb_any=np.concatenate(amb_any_all) if amb_any_all else np.empty(0, bool),
             amb_final=np.concatenate(amb_final_all) if amb_final_all else np.empty(0, bool),
             min_dR_any=np.concatenate(min_any_all) if min_any_all else np.empty(0, np.float32),
             min_dR_final=np.concatenate(min_final_all) if min_final_all else np.empty(0, np.float32),
             n_rows=np.array([keys.size], dtype=np.int64))
    n = keys.size
    doc = {
        "schema": "t7a_j6_ambiguity_scan_v1",
        "generated_by": "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/t7a_j6_scan_ambiguity.py",
        "generated_at_utc": utcnow(),
        "source": {
            "path": disp(args.root),
            "tree": "Events", "tree_num_entries": num_entries,
            "entry_start": 0, "entry_stop": stop, "step_size": args.step,
            "branches": BRANCHES,
        },
        "definition": {
            "matched_muon": "same selection as code/t4_e3.py: |genPartIdx| valid, "
                            "|gen_pdgId| == 13, dR(reco,gen) < 0.1, gen_pt > 3 GeV, "
                            "|gen_eta| < 2.5",
            "other_muon": "another GenPart entry with |pdgId| == 13 in the same "
                          "event, dR(matched gen muon, other) < 0.1",
            "amb_any": "other muon with any status",
            "amb_final": "other muon with status == 1 (final state); the primary "
                         "variant",
            "duplicates": "pairs with dR <= 1e-4 are treated as duplicate copies "
                          "of one particle and excluded from ambiguity",
        },
        "cache": disp(args.out),
        "counters": counters,
        "summary": {
            "n_rows": int(n),
            "fraction_amb_any": (float(np.mean(np.concatenate(amb_any_all)))
                                 if n and amb_any_all else None),
            "fraction_amb_final": (float(np.mean(np.concatenate(amb_final_all)))
                                   if n and amb_final_all else None),
            "min_dR_final_percentiles": _finite_percentiles(
                np.concatenate(min_final_all) if min_final_all else np.empty(0)),
            "min_dR_any_percentiles": _finite_percentiles(
                np.concatenate(min_any_all) if min_any_all else np.empty(0)),
        },
        "hist_n_gen_muons_per_event": {str(k): v for k, v in sorted(hist_gen_muons.items())},
        "elapsed_s": round(time.time() - t0, 1),
    }
    save_json(args.json, doc)
    print(json.dumps(doc["summary"], indent=1), flush=True)
    print("wrote %s and %s (%.0f s)" % (args.out, args.json, time.time() - t0), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
