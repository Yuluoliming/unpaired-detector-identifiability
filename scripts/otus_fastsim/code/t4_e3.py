# -*- coding: utf-8 -*-
"""T4 E3: derive the paired single-muon dataset sim12353_muons_v1 from record 12353.

Task book E3 (docs/OTUS_FASTSIM_T4_P0_DATA_FOLLOWUP_FOR_DEEPSEEK_2026-11-06.md):

  * based on T3 V7 (code/t3_v7.py -> work/datasets/sim12353_muons_v0/), read
    12353 again and write work/datasets/sim12353_muons_v1/; v0 stays untouched;
  * selection: |pdgId| == 13 pairing AND DeltaR(reco, gen) < 0.1, gen pT > 3 GeV,
    gen |eta| < 2.5.  dxy is NOT cut here, it is kept as a flag column;
  * columns: all v0 columns plus dR, pass_dxy, charge_match, evt_gen_category;
  * split unchanged: event % 10 == 0 -> test, == 1 -> val, else train;
  * same format / shards (<= 2e6 rows) / manifest as v0, manifest additionally
    records the v0 -> v1 changes;
  * golden_values.json: rows per split and pass_dxy == 1 rows per split; train
    r_k med / sigma68 for the full sample and per D4 cell, for pass_dxy all and
    pass_dxy == 1; evt_gen_category counts; read/write timings.

The E2 charge-misidentification table is accumulated in the SAME single pass
(task book efficiency hint) through code/t4_e2_charge.py.

Usage (from the workspace root):
    $env:PYTHONIOENCODING='utf-8'; py -3.10 code/t4_e3.py
Dry run on a truncated tree (writes to .../sim12353_muons_v1/_dryrun/):
    $env:T4_E3_DRY='1'; py -3.10 code/t4_e3.py
"""
import json
import os
import sys
import time
from datetime import datetime, timezone

import awkward as ak
import numpy as np

import t3_common as C
import t3_v7 as V7
import t4_e2_charge as E2

# --------------------------------------------------------------------------- #
# configuration
# --------------------------------------------------------------------------- #
DATASET = "sim12353_muons_v1"
OUT_DIR = os.path.join(C.ROOT_DIR, "work", "datasets", DATASET)
V0_DIR = os.path.join(C.ROOT_DIR, "work", "datasets", "sim12353_muons_v0")
STEP_EVENTS = V7.STEP_EVENTS
MAX_ROWS = V7.MAX_ROWS
BRANCHES = V7.BRANCHES

SPLIT_CODES = V7.SPLIT_CODES
SPLIT_NAMES = V7.SPLIT_NAMES
CELL_LABELS = C.cell_labels()

# evt_gen_category encoding (int8), task book E3.2
CATEGORIES = {"other": 0, "mumu": 1, "ee": 2, "tautau": 3}
CAT_NAMES = ["other", "mumu", "ee", "tautau"]

# v0 columns keep their names, order and dtypes; the four new columns are
# appended after split, so the first 30 columns are exactly the v0 column list.
NEW_COLS = [
    ("dR", np.float32, "muon"),
    ("pass_dxy", np.uint8, "muon"),
    ("charge_match", np.uint8, "muon"),
    ("evt_gen_category", np.int8, "event"),
]
COLS = list(V7.COLS) + NEW_COLS
COL_NAMES = [c[0] for c in COLS]
COL_DTYPES = {name: np.dtype(dt) for name, dt, _ in COLS}
assert COL_NAMES[:len(V7.COL_NAMES)] == V7.COL_NAMES
assert COL_NAMES[-4:] == [c[0] for c in NEW_COLS]


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def has_any(mask, ev_per_gen, nev):
    """Per-event boolean: does the event contain at least one particle of mask?"""
    if not mask.any():
        return np.zeros(nev, dtype=bool)
    return np.bincount(ev_per_gen[mask], minlength=nev) > 0


def categories_of_chunk(gen_pdgid, gen_status, ev_per_gen, nev):
    """Event-level gen final-state category (int8, CATEGORIES).

    Rule, applied literally in this order (task book E3.2):
      1. any GenPart with |pdgId| == 15                    -> tautau
      2. at least one status-1 mu+ AND one status-1 mu-    -> mumu
      3. at least one e+ AND one e-                        -> ee
      4. otherwise                                         -> other

    Two deliberate readings, both recorded in the manifest and probed by the
    returned diagnostics:
      * tau: no status requirement (literal rule).  The tau status histogram and
        the number of tautau events would-be-lost if status == 2 were required
        are returned so the choice can be audited;
      * electron: status == 1 is required for both e+ and e- (same final-state
        criterion as for muons).  The e status histogram and the number of
        events whose category would change without that requirement are
        returned; in this sample the two readings agree (diagnostic value 0).
    """
    abs_pdg = np.abs(gen_pdgid)
    st1 = gen_status == 1
    tau = abs_pdg == 15
    tau_st2 = tau & (gen_status == 2)
    mu_p = (gen_pdgid == 13) & st1
    mu_m = (gen_pdgid == -13) & st1
    e_p = (gen_pdgid == 11) & st1
    e_m = (gen_pdgid == -11) & st1
    e_p_any = gen_pdgid == 11
    e_m_any = gen_pdgid == -11

    has_tau = has_any(tau, ev_per_gen, nev)
    has_tau2 = has_any(tau_st2, ev_per_gen, nev)
    has_mumu = has_any(mu_p, ev_per_gen, nev) & has_any(mu_m, ev_per_gen, nev)
    has_ee = has_any(e_p, ev_per_gen, nev) & has_any(e_m, ev_per_gen, nev)
    has_ee_any = (has_any(e_p_any, ev_per_gen, nev)
                  & has_any(e_m_any, ev_per_gen, nev))

    cat = np.full(nev, CATEGORIES["other"], dtype=np.int8)
    cat[has_ee] = CATEGORIES["ee"]
    cat[has_mumu] = CATEGORIES["mumu"]
    cat[has_tau] = CATEGORIES["tautau"]

    diag = {
        "n_events_tau_any": int(has_tau.sum()),
        "n_events_tau_status2": int(has_tau2.sum()),
        "n_events_tautau_lost_if_status2_required": int((has_tau & ~has_tau2).sum()),
        "n_events_category_changed_if_ee_any_status":
            int((has_ee != has_ee_any).sum()),
        "tau_status_hist": np.bincount(gen_status[tau].astype(np.int64))
        if tau.any() else np.zeros(0, dtype=np.int64),
        "e_status_hist": np.bincount(gen_status[e_p_any | e_m_any].astype(np.int64))
        if (e_p_any | e_m_any).any() else np.zeros(0, dtype=np.int64),
    }
    return cat, diag


def _hist_to_dict(hist):
    return {str(i): int(c) for i, c in enumerate(hist) if c}


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main():
    t_start = time.time()
    dry = os.environ.get("T4_E3_DRY") == "1"
    skip_adler = os.environ.get("T4_E3_SKIP_ADLER") == "1"
    entry_stop = None
    if os.environ.get("T4_E3_ENTRY_STOP"):
        entry_stop = int(os.environ["T4_E3_ENTRY_STOP"])
    elif dry:
        entry_stop = 300_000
    out_dir = os.environ.get("T4_E3_OUT_DIR", OUT_DIR)
    e2_out = E2.E2_JSON
    if dry:
        out_dir = os.path.join(OUT_DIR, "_dryrun")
        e2_out = os.path.join(out_dir, "E2_charge_misid.json")
    os.makedirs(out_dir, exist_ok=True)
    print("dataset %s -> %s  entry_stop=%s" % (DATASET, out_dir, entry_stop),
          flush=True)

    src_size = os.path.getsize(C.MC)
    print("source %s  %.3f GB" % (C.MC, src_size / 1e9), flush=True)
    t0 = time.time()
    src_adler = None if skip_adler else V7.adler32_file(C.MC)
    t_adler = time.time() - t0
    print("adler32 %s  (%.1f s)"
          % ("skipped" if src_adler is None else "0x%08x" % src_adler, t_adler),
          flush=True)

    writer = V7.ShardWriter(out_dir, COL_NAMES)
    acc = E2.ChargeMisidAccumulator()

    n_rows_total = 0
    split_counts = {name: 0 for name in SPLIT_CODES}
    split_passdxy = {name: 0 for name in SPLIT_CODES}
    cat_counts = np.zeros((3, 4), dtype=np.int64)     # split x category rows
    ev_cat_counts = np.zeros(4, dtype=np.int64)        # events per category
    rk_train, cell_train, pd_train = [], [], []
    t_read = 0.0
    t_proc = 0.0
    t_e2 = 0.0
    n_chunks = 0
    n_events = 0
    n_pairs_e2 = 0
    n_pass_dxy_total = 0
    tau_diag = {
        "n_events_tau_any": 0, "n_events_tau_status2": 0,
        "n_events_tautau_lost_if_status2_required": 0,
        "n_events_category_changed_if_ee_any_status": 0,
        "tau_status_hist": {}, "e_status_hist": {},
    }

    iterator = C.iter_mc(BRANCHES, step=STEP_EVENTS, entry_stop=entry_stop)
    ev0 = 0
    while True:
        t_read0 = time.time()
        try:
            arr = next(iterator)
        except StopIteration:
            break
        t_read += time.time() - t_read0
        t_chunk = time.time()
        nev = len(arr)
        ev_index = np.arange(ev0, ev0 + nev, dtype=np.int64)
        run = ak.to_numpy(arr["run"]).astype(np.int32)
        lumi = ak.to_numpy(arr["luminosityBlock"]).astype(np.int32)
        event = ak.to_numpy(arr["event"]).astype(np.int64)
        pv_npvs = ak.to_numpy(arr["PV_npvs"]).astype(np.int32)
        n_muon = ak.to_numpy(arr["nMuon"]).astype(np.int32)
        hlt = np.stack([ak.to_numpy(arr[b]).astype(np.uint8)
                        for b in V7.HLT_BRANCHES], axis=1)

        # flatten every jagged branch exactly once per chunk
        mu = {b: V7.flat(arr, b) for b in V7.MUON_BRANCHES}
        gen = {b: V7.flat(arr, b) for b in V7.GEN_BRANCHES}
        mu_cnt = ak.to_numpy(ak.num(arr["Muon_pt"], axis=1)).astype(np.int64)
        gen_cnt = ak.to_numpy(ak.num(arr["GenPart_pt"], axis=1)).astype(np.int64)
        mu_off = np.zeros(nev + 1, dtype=np.int64)
        np.cumsum(mu_cnt, out=mu_off[1:])
        gen_off = np.zeros(nev + 1, dtype=np.int64)
        np.cumsum(gen_cnt, out=gen_off[1:])
        ev_per_mu = np.repeat(np.arange(nev, dtype=np.int64), mu_cnt)
        ev_per_gen = np.repeat(np.arange(nev, dtype=np.int64), gen_cnt)
        mu_start = np.zeros(nev, dtype=np.int64)
        if mu_cnt.sum() > 0:
            mu_start[1:] = mu_off[1:-1]
        muon_index = np.arange(mu_off[-1], dtype=np.int64) - np.repeat(mu_start, mu_cnt)

        # gen arrays (valid globally; index with gabs built below)
        gpt = gen["GenPart_pt"].astype(np.float64)
        geta = gen["GenPart_eta"].astype(np.float64)
        gphi = gen["GenPart_phi"].astype(np.float64)
        gpdg = gen["GenPart_pdgId"].astype(np.int32)
        gstatus = gen["GenPart_status"].astype(np.int16)

        # reco arrays used by the pairing and the dR column
        rpt = mu["Muon_pt"].astype(np.float64)
        reta = mu["Muon_eta"].astype(np.float64)
        rphi = mu["Muon_phi"].astype(np.float64)
        rq = mu["Muon_charge"].astype(np.int32)
        rdxy = mu["Muon_dxy"].astype(np.float32)

        # --- pairing: Muon_genPartIdx -> GenPart, as in T3 V7 ------------------
        gidx = mu["Muon_genPartIdx"].astype(np.int64)
        valid = (gidx >= 0) & (gidx < gen_cnt[ev_per_mu])
        gabs = gen_off[ev_per_mu] + np.where(valid, gidx, 0)

        # --- DeltaR(reco, gen), computed once and reused by E2 and E3 ---------
        nmu = int(mu_off[-1])
        dR = np.full(nmu, np.inf, dtype=np.float64)
        vi = np.nonzero(valid)[0]
        if vi.size:
            gi = gabs[vi]
            deta = reta[vi] - geta[gi]
            dphi = (rphi[vi] - gphi[gi] + np.pi) % (2.0 * np.pi) - np.pi
            dR[vi] = np.hypot(deta, dphi)
        del vi

        # --- E2: |pdgId| == 13 & dR < 0.1, no other cut -----------------------
        e2 = valid & (np.abs(gpdg[gabs]) == 13) & (dR < 0.1)
        n_e2 = int(e2.sum())
        if n_e2:
            ge2 = gabs[e2]
            t_e2_0 = time.time()
            acc.add(gpt[ge2], geta[ge2], gpdg[ge2], rq[e2], rdxy[e2])
            t_e2 += time.time() - t_e2_0
            n_pairs_e2 += n_e2

        # --- E3: E2 sample + gen acceptance ----------------------------------
        sel = e2 & (gpt[gabs] > 3.0) & (np.abs(geta[gabs]) < 2.5)
        nsel = int(sel.sum())

        # event-level gen category (only needed when rows are written, but the
        # diagnostics are cheap and are kept for every chunk)
        cat, diag = categories_of_chunk(gpdg, gstatus, ev_per_gen, nev)
        for kk in ("n_events_tau_any", "n_events_tau_status2",
                   "n_events_tautau_lost_if_status2_required",
                   "n_events_category_changed_if_ee_any_status"):
            tau_diag[kk] += int(diag[kk])
        for kk in ("tau_status_hist", "e_status_hist"):
            for i, cnt in _hist_to_dict(diag[kk]).items():
                tau_diag[kk][i] = tau_diag[kk].get(i, 0) + int(cnt)
        ev_cat_counts += np.bincount(cat.astype(np.int64), minlength=4)
        n_chunks += 1
        n_events += nev

        if nsel > 0:
            ev_sel = ev_per_mu[sel]
            gm = gabs[sel]
            gpt_s = gpt[gm]
            geta_s = geta[gm]
            gphi_s = gphi[gm]
            gpdg_s = gpdg[gm]
            gst_s = gstatus[gm]
            rpt_s = rpt[sel]
            reta_s = reta[sel]
            rphi_s = rphi[sel]
            rq_s = rq[sel]
            rdxy_s = rdxy[sel]
            dR_s = dR[sel]
            mi_s = muon_index[sel]
            split = V7.split_of(event[ev_sel])

            # other selected muon in the same event: only when exactly 2 exist
            cnt_sel = np.bincount(ev_sel, minlength=nev)
            other = np.full(nsel, -1, dtype=np.int32)
            rows2 = np.where(cnt_sel[ev_sel] == 2)[0]
            if rows2.size:
                other[rows2[0::2]] = mi_s[rows2[1::2]]
                other[rows2[1::2]] = mi_s[rows2[0::2]]

            pass_dxy = (np.abs(rdxy_s.astype(np.float64)) < 0.05).astype(np.uint8)
            charge_match = (rq_s == -np.sign(gpdg_s)).astype(np.uint8)
            cat_sel = cat[ev_sel]

            cols = {
                "event_index": ev_index[ev_sel].astype(np.int32),
                "run": run[ev_sel],
                "luminosityBlock": lumi[ev_sel],
                "event": event[ev_sel],
                "PV_npvs": pv_npvs[ev_sel],
                "nMuon": n_muon[ev_sel],
                V7.HLT_BRANCHES[0]: hlt[ev_sel, 0],
                V7.HLT_BRANCHES[1]: hlt[ev_sel, 1],
                V7.HLT_BRANCHES[2]: hlt[ev_sel, 2],
                "muon_index": mi_s.astype(np.int32),
                "gen_pt": gpt_s,
                "gen_eta": geta_s,
                "gen_phi": gphi_s,
                "gen_charge": (-np.sign(gpdg_s)).astype(np.int8),
                "gen_status": gst_s,
                "reco_pt": rpt_s,
                "reco_eta": reta_s,
                "reco_phi": rphi_s,
                "reco_charge": rq_s.astype(np.int8),
                "pfRelIso03_all": mu["Muon_pfRelIso03_all"].astype(np.float32)[sel],
                "pfRelIso04_all": mu["Muon_pfRelIso04_all"].astype(np.float32)[sel],
                "dxy": rdxy_s,
                "dxyErr": mu["Muon_dxyErr"].astype(np.float32)[sel],
                "dz": mu["Muon_dz"].astype(np.float32)[sel],
                "dzErr": mu["Muon_dzErr"].astype(np.float32)[sel],
                "softId": mu["Muon_softId"].astype(np.uint8)[sel],
                "tightId": mu["Muon_tightId"].astype(np.uint8)[sel],
                "jetIdx": mu["Muon_jetIdx"].astype(np.int32)[sel],
                "other_muon_index": other,
                "split": split,
                "dR": dR_s.astype(np.float32),
                "pass_dxy": pass_dxy,
                "charge_match": charge_match,
                "evt_gen_category": cat_sel.astype(np.int8),
            }
            for name in COL_NAMES:
                assert cols[name].dtype == COL_DTYPES[name], (name, cols[name].dtype)
            assert cols["evt_gen_category"].dtype == np.dtype(np.int8)

            writer.add(cols)
            n_rows_total += nsel
            for code, name in SPLIT_NAMES.items():
                m = split == code
                split_counts[name] += int(m.sum())
                split_passdxy[name] += int(pass_dxy[m].sum())
            cat_counts += np.bincount((split.astype(np.int64) * 4
                                       + cat_sel.astype(np.int64)).ravel(),
                                      minlength=12).reshape(3, 4)
            n_pass_dxy_total += int(pass_dxy.sum())

            # golden values use the train split only
            tr = split == SPLIT_CODES["train"]
            if tr.any():
                rk = np.divide(gpt_s[tr], rpt_s[tr],
                               out=np.full(int(tr.sum()), np.nan),
                               where=rpt_s[tr] != 0) - 1.0
                rk_train.append(rk)
                cell_train.append(C.cell_of(gpt_s[tr], geta_s[tr]).astype(np.int16))
                pd_train.append(pass_dxy[tr])

        t_proc += time.time() - t_chunk
        ev0 += nev
        if n_chunks % 5 == 0:
            print("  chunk %3d  events=%d  rows=%d  elapsed=%.0f s"
                  % (n_chunks, ev0, n_rows_total, time.time() - t_start), flush=True)

    writer.close()
    t_total = time.time() - t_start
    t_process = max(0.0, t_proc - writer.write_s)
    t_iter = t_read + t_proc

    # ---------------- golden values ----------------
    rk_tr = np.concatenate(rk_train) if rk_train else np.empty(0, dtype=np.float64)
    cell_tr = np.concatenate(cell_train) if cell_train else np.empty(0, dtype=np.int16)
    pd_tr = np.concatenate(pd_train) if pd_train else np.empty(0, dtype=np.uint8)
    rk_tr = np.asarray(rk_tr, dtype=np.float64)

    samples = {}
    for tag, desc, mask in (
            ("pass_dxy_all", "train split, all rows (pass_dxy 0 and 1)",
             np.ones(rk_tr.size, dtype=bool)),
            ("pass_dxy_eq_1", "train split, rows with pass_dxy == 1",
             pd_tr == 1)):
        r = rk_tr[mask]
        c = cell_tr[mask]
        fin = np.isfinite(r)
        n_nonfinite = int((~fin).sum())
        r = r[fin]
        c = c[fin]
        cells = []
        for i in range(C.N_ETA):
            for j in range(C.N_PT):
                cell = i * C.N_PT + j
                st = C.stats(r[c == cell])
                cells.append({
                    "cell": cell,
                    "eta_bin": i,
                    "pt_bin": j,
                    "eta_range": [float(C.ETA_EDGES[i]), float(C.ETA_EDGES[i + 1])],
                    "pt_range": [float(C.PT_EDGES[j]), float(C.PT_EDGES[j + 1])],
                    "N": st["N"],
                    "med": st["med"],
                    "sigma68": st["sigma68"],
                    "sigma_IQR": st["sigma_IQR"],
                    "f3": st["f3"],
                    "f5": st["f5"],
                })
        samples[tag] = {
            "sample": desc,
            "n_used": int(r.size),
            "n_nonfinite_dropped": n_nonfinite,
            "all": C.stats(r),
            "cells": cells,
            "outside_grid": C.stats(r[c < 0]),
        }

    cat_rows = {}
    for i, (code, name) in enumerate(SPLIT_NAMES.items()):
        cat_rows[name] = {c: int(cat_counts[i, k]) for k, c in enumerate(CAT_NAMES)}
    cat_rows["total"] = {c: int(cat_counts[:, k].sum())
                         for k, c in enumerate(CAT_NAMES)}
    cat_total_rows = sum(cat_rows["total"].values())
    assert cat_total_rows == n_rows_total, (cat_total_rows, n_rows_total)

    golden = {
        "dataset": DATASET,
        "generated_by": "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/t4_e3.py",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_rows": {"train": int(split_counts["train"]),
                   "val": int(split_counts["val"]),
                   "test": int(split_counts["test"]),
                   "total": int(n_rows_total)},
        "n_rows_pass_dxy": {"train": int(split_passdxy["train"]),
                            "val": int(split_passdxy["val"]),
                            "test": int(split_passdxy["test"]),
                            "total": int(n_pass_dxy_total),
                            "definition": "rows with pass_dxy == 1 (|Muon_dxy| < "
                                          "0.05 cm); the D4 default training "
                                          "sample is train & pass_dxy == 1"},
        "n_rows_pass_dxy_fraction": {
            name: (float(split_passdxy[name]) / split_counts[name]
                   if split_counts[name] else None)
            for name in SPLIT_CODES},
        "split_column": {
            "column": "split",
            "dtype": "uint8",
            "encoding": SPLIT_CODES,
            "rule": "test if event % 10 == 0; val if event % 10 == 1; else train",
        },
        "r_k": {
            "definition": "gen_pt / reco_pt - 1",
            "sample": "train split only, finite values; two variants: pass_dxy "
                      "all and pass_dxy == 1",
            "samples": samples,
        },
        "evt_gen_category": {
            "encoding": CATEGORIES,
            "rule": ("GenPart contains |pdgId| == 15 -> tautau; else at least one "
                     "status-1 mu+ and one status-1 mu- -> mumu; else at least one "
                     "e+ and one e- (both status 1) -> ee; else other"),
            "counts_by_split": cat_rows,
            "counts_note": "counts are muon-row counts (one selected muon per row); "
                           "the event-level category is repeated on every row of "
                           "the event",
            "n_events_by_category": {c: int(ev_cat_counts[k])
                                     for k, c in enumerate(CAT_NAMES)},
            "tau_status_choice": ("task-book rule applied literally: any GenPart "
                                  "with |pdgId| == 15, no status requirement; the "
                                  "diagnostic below counts the events that would "
                                  "be lost if status == 2 were required"),
            "diagnostics": tau_diag,
        },
        "grid": {
            "eta_edges": [float(x) for x in C.ETA_EDGES],
            "pt_edges": [float(x) for x in C.PT_EDGES],
            "cell_index": "eta_bin * 5 + pt_bin, from gen-level pT and |eta|",
            "outside_bucket": "cell index -1 (gen pT 3-3.5 GeV or |eta| 2.4-2.5)",
        },
        "timing": {
            "source_adler32_s": round(t_adler, 3),
            "read_s": round(t_read, 3),
            "process_s": round(t_process, 3),
            "write_s": round(writer.write_s, 3),
            "iteration_s": round(t_iter, 3),
            "e2_accumulate_s": round(t_e2, 3),
            "total_wall_s": round(t_total, 3),
            "note": "read_s = wall time waiting for uproot to decode each next "
                    "chunk (source read); write_s = np.savez_compressed + sha256 "
                    "of the shards; process_s = chunk selection/gather and "
                    "golden-value collection = iteration_s - write_s; "
                    "e2_accumulate_s is the E2 binning inside process_s (the "
                    "single shared pass, task book efficiency hint).",
        },
        "note": "golden values for CI; med and sigma68 from t3_common.stats "
                "(sigma68 = (q84-q16)/2 over muon rows).  Re-derived "
                "independently from the written npz shards by "
                "code/t4_e2_charge.py --check-v1 (crosscheck_from_npz.json).",
    }
    golden_path = os.path.join(out_dir, "golden_values.json")
    with open(golden_path, "w", encoding="utf-8") as fh:
        json.dump(golden, fh, ensure_ascii=False, indent=1)

    # ---------------- E2 table (same single pass) ----------------
    t_e2_0 = time.time()
    e2_json = acc.finalize({
        "generated_by": "code/t4_e3.py (shared single pass) + code/t4_e2_charge.py",
        "generated_at_utc": golden["generated_at_utc"],
        "source": {
            "path": C.MC,
            "tree": "Events",
            "size_bytes": int(src_size),
            "adler32": None if src_adler is None else "0x%08x" % src_adler,
            "adler32_decimal": None if src_adler is None else int(src_adler),
            "n_events_processed": int(ev0),
            "entry_stop": entry_stop,
            "n_events_note": "full tree" if entry_stop is None else
                             "TRUNCATED run (dry/test mode)",
        },
        "timing": golden["timing"],
    })
    os.makedirs(os.path.dirname(e2_out), exist_ok=True)
    with open(e2_out, "w", encoding="utf-8") as fh:
        json.dump(e2_json, fh, ensure_ascii=False, indent=1)
    t_e2_json = time.time() - t_e2_0

    # ---------------- manifest ----------------
    total_size = sum(s["size_bytes"] for s in writer.shards)
    v0_man = None
    v0_man_path = os.path.join(V0_DIR, "manifest.json")
    if os.path.exists(v0_man_path):
        with open(v0_man_path, encoding="utf-8") as fh:
            v0_man = json.load(fh)
    changes = {
        "v0_dataset": "D:/otus_program_data/otus_fastsim/datasets/sim12353_muons_v0",
        "v0_manifest": "D:/otus_program_data/otus_fastsim/datasets/sim12353_muons_v0/manifest.json",
        "v0_generated_by": None if v0_man is None else v0_man.get("generated_by"),
        "v0_n_rows": None if v0_man is None else int(v0_man["n_rows"]),
        "v1_n_rows": int(n_rows_total),
        "n_rows_removed_by_dR_cut": (None if v0_man is None
                                     else int(v0_man["n_rows"]) - int(n_rows_total)),
        "n_rows_ratio_v1_over_v0": (None if v0_man is None
                                    else float(n_rows_total) / float(v0_man["n_rows"])),
        "added_selection": "DeltaR(reco, gen) < 0.1 (v1 selection == v0 selection "
                           "AND dR < 0.1, so the row difference above is exactly "
                           "the dR cut)",
        "added_columns": [c[0] for c in NEW_COLS],
        "column_order": "the first 30 columns keep the v0 names, order and "
                        "dtypes; dR, pass_dxy, charge_match, evt_gen_category are "
                        "appended after split",
        "dxy": "not used in the v1 selection; kept as the dxy column and "
               "additionally flagged by pass_dxy",
        "other_muon_index": "code unchanged, but it counts the v1 selection "
                            "(dR < 0.1 included), so it can differ from v0 in "
                            "events where the dR cut removes one of the two muons",
        "unchanged": "source file/tree, split rule, shard size, manifest/golden "
                     "layout, dtype policy for the v0 columns",
    }
    manifest = {
        "dataset": DATASET,
        "description": "Derived paired single-muon dataset from CMS Open Data "
                       "record 12353 (DYJetsToLL, 2012 simulation). One row per "
                       "reco muon matched to a GenPart with |pdgId| == 13 and "
                       "DeltaR(reco, gen) < 0.1, gen pT > 3 GeV and gen |eta| < "
                       "2.5; dxy is not cut, it is kept as the pass_dxy flag.",
        "generated_by": "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/t4_e3.py",
        "generated_at_utc": golden["generated_at_utc"],
        "source": {
            "path": C.MC,
            "tree": "Events",
            "size_bytes": int(src_size),
            "adler32": None if src_adler is None else "0x%08x" % src_adler,
            "adler32_decimal": None if src_adler is None else int(src_adler),
            "adler32_matches_v0_source": (None if v0_man is None
                                          else v0_man["source"]["adler32"]
                                          == (None if src_adler is None
                                              else "0x%08x" % src_adler)),
            "n_events_processed": int(ev0),
            "entry_stop": entry_stop,
            "entry_range_note": "full tree, 0 .. n_events_processed"
                                if entry_stop is None else
                                "TRUNCATED run (dry/test mode)",
        },
        "selection": {
            "gen_abs_pdgid": 13,
            "gen_pt_min_gev": 3.0,
            "gen_abs_eta_max": 2.5,
            "delta_r_max": 0.1,
            "delta_r_definition": "sqrt(dEta^2 + dPhi^2) with dPhi folded to "
                                  "(-pi, pi]; reco and gen arrays, float64",
            "matching": "Muon_genPartIdx >= 0 and < nGenPart",
            "dxy": "not cut here; pass_dxy = 1 if |Muon_dxy| < 0.05 cm",
            "note": "gen_charge = -sign(pdgId); pdgId +13 is mu-.",
        },
        "row_meaning": "one selected muon",
        "n_rows": int(n_rows_total),
        "n_rows_pass_dxy": int(n_pass_dxy_total),
        "n_rows_by_split": {name: int(split_counts[name]) for name in SPLIT_CODES},
        "n_rows_pass_dxy_by_split": {name: int(split_passdxy[name])
                                     for name in SPLIT_CODES},
        "n_shards": len(writer.shards),
        "max_rows_per_shard": MAX_ROWS,
        "shards": writer.shards,
        "total_size_bytes": int(total_size),
        "columns": [{"name": name, "dtype": str(np.dtype(dt)), "level": level}
                    for name, dt, level in COLS],
        "new_columns": [
            {"name": "dR", "dtype": "float32", "level": "muon",
             "definition": "DeltaR(reco, gen) = sqrt(dEta^2 + dPhi^2), dPhi folded "
                           "to (-pi, pi]; computed in float64, stored float32; "
                           "every row satisfies dR < 0.1"},
            {"name": "pass_dxy", "dtype": "uint8", "level": "muon",
             "definition": "1 if |Muon_dxy| < 0.05 cm else 0 (NaN -> 0); the D4 "
                           "default training sample is pass_dxy == 1"},
            {"name": "charge_match", "dtype": "uint8", "level": "muon",
             "definition": "1 if Muon_charge == -sign(GenPart_pdgId) (q_reco == "
                           "q_gen) else 0"},
            {"name": "evt_gen_category", "dtype": "int8", "level": "event",
             "definition": "event-level gen final-state category: 0 other, 1 mumu, "
                           "2 ee, 3 tautau; encoding in evt_gen_category below; "
                           "repeated on every row of the event"},
        ],
        "evt_gen_category": {
            "encoding": CATEGORIES,
            "rule": ("GenPart contains |pdgId| == 15 -> tautau; else at least one "
                     "status-1 mu+ and one status-1 mu- -> mumu; else at least one "
                     "e+ and one e- (both status 1) -> ee; else other"),
            "tau_status_choice": ("literal task-book rule: ANY GenPart with "
                                  "|pdgId| == 15, no status requirement.  In this "
                                  "sample the tau particles appear with the status "
                                  "histogram given in the diagnostics; the number "
                                  "of events that would change category if "
                                  "status == 2 were required is recorded as "
                                  "n_events_tautau_lost_if_status2_required."),
            "electron_status_choice": ("status == 1 required for both e+ and e- "
                                       "(same final-state criterion as for muons); "
                                       "the number of events whose category would "
                                       "change without that requirement is "
                                       "n_events_category_changed_if_ee_any_status "
                                       "(0 in this sample)"),
            "diagnostics": tau_diag,
        },
        "split": {
            "column": "split",
            "encoding": SPLIT_CODES,
            "rule": "test if event % 10 == 0; val if event % 10 == 1; else train",
        },
        "dtype_note": "gen_pt/gen_eta/gen_phi and reco_pt/reco_eta/reco_phi are "
                      "stored as float64 so that r_k = gen_pt/reco_pt - 1 keeps "
                      "its precision; the remaining reco quantities keep the "
                      "float32 precision of the source branches; dR is float32 "
                      "(it is a selection quantity only); the four new columns "
                      "are uint8/int8. event_index/run/luminosityBlock are int32, "
                      "event is int64, other indices are int32.",
        "changes_vs_v0": changes,
        "self_checks": {
            "sum_shard_rows_eq_n_rows": bool(
                sum(s["rows"] for s in writer.shards) == n_rows_total),
            "split_counts_sum_eq_n_rows": bool(
                sum(split_counts.values()) == n_rows_total),
            "pass_dxy_counts_le_split_counts": bool(all(
                split_passdxy[name] <= split_counts[name] for name in SPLIT_CODES)),
            "category_rows_sum_eq_n_rows": bool(cat_total_rows == n_rows_total),
            "e2_pairs_ge_v1_rows": bool(acc.n.sum() >= n_rows_total),
            "e2_pairs_sum_eq_accumulated": bool(acc.n.sum() == n_pairs_e2),
            "n_events_processed_eq_v0": (None if v0_man is None else bool(
                ev0 == v0_man["source"]["n_events_processed"])),
        },
        "golden_values": "golden_values.json",
        "e2_json": e2_out,
        "timing": golden["timing"],
        "environment": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "awkward": ak.__version__,
            "uproot": __import__("uproot").__version__,
            "scipy": __import__("scipy").__version__,
            "step_size_events": STEP_EVENTS,
        },
    }
    manifest_path = os.path.join(out_dir, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=1)

    print("done: rows=%d pass_dxy=%d shards=%d total=%.3f GB wall=%.1f s"
          % (n_rows_total, n_pass_dxy_total, len(writer.shards),
             total_size / 1e9, t_total), flush=True)
    print("split:", split_counts, flush=True)
    print("pass_dxy:", split_passdxy, flush=True)
    print("categories:", {c: int(ev_cat_counts[k]) for k, c in enumerate(CAT_NAMES)},
          flush=True)
    print("e2 pairs:", int(acc.n.sum()), " e2 json write %.1f s" % t_e2_json,
          flush=True)
    print("manifest:", manifest_path)
    print("golden  :", golden_path)
    print("e2      :", e2_out, flush=True)


if __name__ == "__main__":
    main()
