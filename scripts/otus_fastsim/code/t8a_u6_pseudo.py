# -*- coding: utf-8 -*-
"""T8a U6 stage 1: build the pseudo-data samples for the closure.

C-Z    : 12353 validation events (event % 10 == 1), the two B' matched
         opposite-sign muons of the event (dR < 0.01, pass_dxy == 1), with the
         same muon acceptance as the data analysis (pt > 3.5, |eta| < 2.4).
C-onia : fsr_v1-equivalent biased_v1 FSR-on generator muons for J/psi,
         psi(2S), Upsilon(1S); one B0 copy per pair (seed 20271401),
         acceptance applied afterwards.

Outputs (npz, all float64 unless noted):
  work/closure/cz_pseudo_val.npz
      reco_* and gen_* arrays (pt/eta/phi/q of the two muons), n_events,
      event_id (int64)
  work/closure/conia_pseudo_<state>.npz
      gen_* (truth before K_sim), reco_* (pseudo-data), weight (gen weight),
      m_onium, pt_onium
Verify summary: verify/T8a/U6_pseudo.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\src")))

from otus_fastsim.caliber import mask_from_mapping as caliber_mask  # noqa: E402
from otus_fastsim.closure.pseudo import acceptance_mask, load_b0  # noqa: E402

DS = Path(r"D:\otus_program_data\otus_fastsim\datasets") / "sim12353_muons_v1"
OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\closure")
VER = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify") / "T8a"

COLS = ["event_index", "event", "muon_index", "gen_pt", "gen_eta", "gen_phi",
        "gen_charge", "reco_pt", "reco_eta", "reco_phi", "reco_charge",
        "other_muon_index", "split", "dR", "pass_dxy"]


def _load_val_rows():
    parts = sorted(DS.glob("part-*.npz"))
    keep = []
    for p in parts:
        d = np.load(p)
        sel = d["split"] == 1
        n = int(sel.sum())
        if n == 0:
            continue
        keep.append({k: d[k][sel] for k in COLS})
    return {k: np.concatenate([c[k] for c in keep]) for k in COLS}


def build_cz(seed=20261107):
    t0 = time.time()
    rows = _load_val_rows()
    n_rows = rows["event_index"].size
    # B' matched and in acceptance (data selection)
    bp = caliber_mask(rows, "Bprime")
    in_acc = ((rows["reco_pt"] > 3.5) & (np.abs(rows["reco_eta"]) < 2.4))
    good = bp & in_acc & (rows["reco_charge"] != 0)
    # index rows by (event_index, muon_index)
    ev = rows["event_index"].astype(np.int64)
    mi = rows["muon_index"].astype(np.int64)
    # group events to count selected muons
    order = np.lexsort((mi, ev))
    ev_s, mi_s, good_s = ev[order], mi[order], good[order]
    uniq, start, counts = np.unique(ev_s, return_index=True, return_counts=True)
    # number of good muons per event
    good_per_event = np.add.reduceat(good_s.astype(np.int64), start)
    n_events_val = int(uniq.size)
    n_two_good = int(np.sum((counts >= 2) & (good_per_event == 2)))
    # map row -> position for partner lookup
    # build dict only for events with exactly two good muons
    sel_ev = uniq[(counts >= 2) & (good_per_event == 2)]
    sel_ev_set = np.zeros(ev.max() + 2, dtype=bool)
    sel_ev_set[sel_ev] = True
    is_sel = sel_ev_set[ev_s] & good_s
    # for selected events, the two good muons; order by muon_index
    # rows sorted by (ev, mi); take position pairs
    idx = np.flatnonzero(is_sel)
    # consecutive pairs within the same event
    pos = np.arange(idx.size)
    a = idx[0::2]
    b = idx[1::2]
    same = ev_s[a] == ev_s[b]
    a, b, e_sel = a[same], b[same], ev_s[a[same]]
    os = rows["reco_charge"][order][a] * rows["reco_charge"][order][b] < 0
    a, b, e_sel = a[os], b[os], e_sel[os]
    # map back to original row indices
    inv = order  # order[pos] = original index
    ra, rb = inv[a], inv[b]
    out = {
        "event_id": rows["event_index"][ra],
        "reco_pt1": rows["reco_pt"][ra], "reco_eta1": rows["reco_eta"][ra],
        "reco_phi1": rows["reco_phi"][ra], "reco_q1": rows["reco_charge"][ra].astype(np.int8),
        "reco_pt2": rows["reco_pt"][rb], "reco_eta2": rows["reco_eta"][rb],
        "reco_phi2": rows["reco_phi"][rb], "reco_q2": rows["reco_charge"][rb].astype(np.int8),
        "gen_pt1": rows["gen_pt"][ra], "gen_eta1": rows["gen_eta"][ra],
        "gen_phi1": rows["gen_phi"][ra], "gen_q1": rows["gen_charge"][ra].astype(np.int8),
        "gen_pt2": rows["gen_pt"][rb], "gen_eta2": rows["gen_eta"][rb],
        "gen_phi2": rows["gen_phi"][rb], "gen_q2": rows["gen_charge"][rb].astype(np.int8),
        "n_val_events": np.int64(n_events_val),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "cz_pseudo_val.npz", **out)
    summary = {
        "n_val_rows": int(n_rows), "n_val_events": n_events_val,
        "n_events_two_good_muons": n_two_good,
        "n_events_two_good_os": int(out["event_id"].size),
        "wall_s": round(time.time() - t0, 2),
    }
    return summary


def build_conia(seed=20271401):
    OUT.mkdir(parents=True, exist_ok=True)
    b0 = load_b0()
    res = {}
    summary = {}
    for state in ("jpsi", "psi2s", "ups1s"):
        p = Path(r"D:\otus_program_data\otus_fastsim\priors") / "biased_v1" / f"{state}_fsr_biased_v1.npz"
        d = np.load(p)
        pt1, eta1, phi1, q1 = d["pt1"], d["eta1"], d["phi1"], d["q1"]
        pt2, eta2, phi2, q2 = d["pt2"], d["eta2"], d["phi2"], d["q2"]
        w = d["weight"].astype(np.float64)
        rng = np.random.default_rng(seed)
        n = pt1.size
        # one B0 copy for the pseudo-data
        from otus_fastsim.closure.pseudo import iter_b0_copies
        chunks = list(iter_b0_copies(pt1, eta1, phi1, q1, n_os=1, rng=rng,
                                     model=b0, chunk=100_000))
        c1 = {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
        chunks2 = list(iter_b0_copies(pt2, eta2, phi2, q2, n_os=1, rng=rng,
                                      model=b0, chunk=100_000))
        c2 = {k: np.concatenate([c[k] for c in chunks2]) for k in chunks2[0]}
        acc = acceptance_mask(c1["pt"], c1["eta"], c2["pt"], c2["eta"])
        res[state] = {
            "gen_pt1": pt1[acc], "gen_eta1": eta1[acc], "gen_phi1": phi1[acc], "gen_q1": q1[acc],
            "gen_pt2": pt2[acc], "gen_eta2": eta2[acc], "gen_phi2": phi2[acc], "gen_q2": q2[acc],
            "reco_pt1": c1["pt"][acc], "reco_eta1": c1["eta"][acc],
            "reco_phi1": c1["phi"][acc], "reco_q1": c1["q"][acc],
            "reco_pt2": c2["pt"][acc], "reco_eta2": c2["eta"][acc],
            "reco_phi2": c2["phi"][acc], "reco_q2": c2["q"][acc],
            "weight": w[acc], "m_onium": d["m_onium"][acc], "pt_onium": d["pt"][acc],
        }
        np.savez_compressed(OUT / f"conia_pseudo_{state}.npz", **res[state])
        summary[state] = {"n_truth": int(n), "n_pseudo": int(acc.sum()),
                          "acceptance": float(acc.mean()),
                          "n_flag": int((c1["flags"] != 0).sum() + (c2["flags"] != 0).sum())}
    return summary


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    VER.mkdir(parents=True, exist_ok=True)
    res = {}
    if stage in ("cz", "all"):
        res["cz"] = build_cz()
        print(json.dumps(res["cz"], indent=1))
    if stage in ("conia", "all"):
        res["conia"] = build_conia()
        print(json.dumps(res["conia"], indent=1))
    jp = VER / "U6_pseudo.json"
    old = json.loads(jp.read_text()) if jp.exists() else {}
    old.update(res)
    jp.write_text(json.dumps(old, indent=1))
    print("written", jp)