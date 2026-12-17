# -*- coding: utf-8 -*-
"""T7a J5.2: derive the FULL cross-process muon datasets sim1235x_muons_full_v1.

Task book J5 (docs/OTUS_FASTSIM_T7a_P2_PREP_AND_BASELINES_FOR_DEEPSEEK_2026-11-06.md):
  * the four cross-process ROOT files (12354 TTbar, 12355/12356/12357
    W1/2/3JetsToLNu) are downloaded to data\mc_raw\<record>\<key>.root by
    code/t7a_download.py (Lead) and adler32-verified there; this script reads
    the LOCAL files (no EOS / no HTTP Range);
  * reproduce the selection and the columns of work/datasets/sim12353_muons_v1
    EXACTLY (code/t4_e3.py, imported not modified; see T4.COLS / T4.COL_NAMES /
    T4.COL_DTYPES / T4.categories_of_chunk): |GenPart_pdgId| == 13 with
    Muon_genPartIdx in range, DeltaR(reco, gen) < 0.1, gen pT > 3 GeV,
    gen |eta| < 2.5. dxy is NOT cut, it is kept as the pass_dxy flag;
  * write work/datasets/sim1235x_muons_full_v1/<key>/part-????.npz (<= 2e6 rows
    per shard, V7.ShardWriter), manifest.json and golden_values.json;
  * golden values: row counts (total and pass_dxy == 1), and for BOTH calibers
    (A = all rows, B = pass_dxy == 1) the r_k med / sigma68 for the full sample
    and for every D4 gen cell;
  * the split column is kept (event % 10) but NOT used: these are cross-process
    evaluation samples, all rows may be used (T6_INTERFACES §4, R3);
  * timings, number of events read, tree num_entries and the source adler32
    check go into manifest.json.

Usage (from the workspace root, system Python with uproot/awkward):
    py -3.10 code\t7a_derive_full.py --record 12354
    py -3.10 code\t7a_derive_full.py --records 12354,12355,12356,12357
    py -3.10 code\t7a_derive_full.py --record 12354 --skip-adler   # debug
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone

import numpy as np
import awkward as ak
import uproot

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import t3_common as C          # noqa: E402
import t3_v7 as V7             # noqa: E402
import t4_e3 as T4             # noqa: E402

# --------------------------------------------------------------------------- #
# configuration
# --------------------------------------------------------------------------- #
ROOT = C.ROOT_DIR
RAW_ROOT = os.path.join(ROOT, "data", "mc_raw")
OUT_ROOT = os.path.join(ROOT, "work", "datasets", "sim1235x_muons_full_v1")
INVENTORY = os.path.join(ROOT, "data_inventory", "raw")
REF_DIR = os.path.join(ROOT, "work", "datasets", "sim12353_muons_v1")
REF_MANIFEST = os.path.join(REF_DIR, "manifest.json")

STEP_EVENTS = V7.STEP_EVENTS        # 1e6 events per uproot chunk (as t4_e3)
MAX_ROWS = V7.MAX_ROWS              # 2e6 rows per npz shard

# "file_key" is the ROOT file stem from the record JSON (data/mc_raw/<record>/<file_key>.root);
# "out_key" is the T6 prefix-set directory name (work/datasets/sim1235x_muons_v1/<out_key>).
RECORDS = [
    {"record": 12354, "file_key": "TTbar", "out_key": "12354_TTbar",
     "title": "TTbar dataset in reduced NanoAOD format for education and outreach"},
    {"record": 12355, "file_key": "W1JetsToLNu", "out_key": "12355_W1JetsToLNu",
     "title": "W1JetsToLNu dataset in reduced NanoAOD format for education and outreach"},
    {"record": 12356, "file_key": "W2JetsToLNu", "out_key": "12356_W2JetsToLNu",
     "title": "W2JetsToLNu dataset in reduced NanoAOD format for education and outreach"},
    {"record": 12357, "file_key": "W3JetsToLNu", "out_key": "12357_W3JetsToLNu",
     "title": "W3JetsToLNu dataset in reduced NanoAOD format for education and outreach"},
]

NEW_COLUMN_DEFS = [
    {"name": "dR", "dtype": "float32", "level": "muon",
     "definition": "DeltaR(reco, gen) = sqrt(dEta^2 + dPhi^2), dPhi folded to "
                   "(-pi, pi]; computed in float64, stored float32; every row "
                   "satisfies dR < 0.1"},
    {"name": "pass_dxy", "dtype": "uint8", "level": "muon",
     "definition": "1 if |Muon_dxy| < 0.05 cm else 0 (NaN -> 0); the D4 default "
                   "training sample is pass_dxy == 1"},
    {"name": "charge_match", "dtype": "uint8", "level": "muon",
     "definition": "1 if Muon_charge == -sign(GenPart_pdgId) (q_reco == q_gen) "
                   "else 0"},
    {"name": "evt_gen_category", "dtype": "int8", "level": "event",
     "definition": "event-level gen final-state category: 0 other, 1 mumu, "
                   "2 ee, 3 tautau; encoding in evt_gen_category below; "
                   "repeated on every row of the event"},
]


# --------------------------------------------------------------------------- #
# small helpers
# --------------------------------------------------------------------------- #
def utcnow():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def load_json(path):
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def dump_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=1)


def hist_dict(arr):
    if arr.size == 0:
        return {}
    u, c = np.unique(arr, return_counts=True)
    return {str(int(k)): int(v) for k, v in zip(u, c)}


def merge_hist(dst, add):
    for k, v in add.items():
        dst[k] = dst.get(k, 0) + int(v)
    return dst


def scipy_version():
    try:
        import scipy
        return scipy.__version__
    except Exception:
        return None


def record_meta(record):
    """Size + adler32 expected for one record, from data_inventory/raw."""
    path = os.path.join(INVENTORY, "record_%s.json" % record)
    doc = load_json(path)
    f = doc["metadata"]["_files"][0]
    checksum = f["checksum"]
    assert checksum.startswith("adler32:"), checksum
    return {
        "record": str(record),
        "key": f["key"],
        "size": int(f["size"]),
        "adler32_hex": checksum.split(":", 1)[1].lower(),
        "adler32_expected": int(checksum.split(":", 1)[1], 16),
        "checksum": checksum,
        "uri": f["uri"],
    }


def source_path(rec):
    return os.path.join(RAW_ROOT, str(rec["record"]), rec["file_key"] + ".root")


# --------------------------------------------------------------------------- #
# chunk selection: identical to code/t4_e3.py main() (the sim12353_muons_v1
# builder).  The only additions are diagnostics that do not change the rows.
# --------------------------------------------------------------------------- #
def counters_new():
    return {
        "n_events": 0,
        "n_chunks": 0,
        "n_muon_objects": 0,
        "n_genpart_objects": 0,
        "step": {
            "genpartidx_valid": 0,
            "abs_pdgid_eq_13": 0,
            "delta_r_lt_0p1": 0,
            "gen_pt_gt_3gev": 0,
            "gen_abs_eta_lt_2p5": 0,
        },
        "n_e2_pairs": 0,
        "n_rows": 0,
        "n_rows_status_ne1": 0,
        "n_rows_status_eq1": 0,
        "row_gen_status_hist": {},
        "n_rows_dR_ge_0p1": 0,
        "dR_max": None,
        "dR_min": None,
        "n_events_with_rows": 0,
        "n_events_with_two_rows": 0,
    }


def process_chunk(arr, ev0, counters, split_counts, split_passdxy, cat_counts,
                  ev_cat_counts, rk_chunks, cell_chunks, pd_chunks):
    """Select one decoded chunk exactly like t4_e3.main() and return the rows
    dict (or None when the chunk has no selected muon)."""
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
    muon_index = (np.arange(mu_off[-1], dtype=np.int64)
                  - np.repeat(mu_start, mu_cnt))

    gpt = gen["GenPart_pt"].astype(np.float64)
    geta = gen["GenPart_eta"].astype(np.float64)
    gphi = gen["GenPart_phi"].astype(np.float64)
    gpdg = gen["GenPart_pdgId"].astype(np.int32)
    gstatus = gen["GenPart_status"].astype(np.int16)

    rpt = mu["Muon_pt"].astype(np.float64)
    reta = mu["Muon_eta"].astype(np.float64)
    rphi = mu["Muon_phi"].astype(np.float64)
    rq = mu["Muon_charge"].astype(np.int32)
    rdxy = mu["Muon_dxy"].astype(np.float32)

    # pairing: Muon_genPartIdx -> GenPart, as in T3 V7 / T4 E3
    gidx = mu["Muon_genPartIdx"].astype(np.int64)
    valid = (gidx >= 0) & (gidx < gen_cnt[ev_per_mu])
    gabs = gen_off[ev_per_mu] + np.where(valid, gidx, 0)

    # DeltaR(reco, gen), float64, dPhi folded to (-pi, pi]
    nmu = int(mu_off[-1])
    dR = np.full(nmu, np.inf, dtype=np.float64)
    vi = np.nonzero(valid)[0]
    if vi.size:
        gi = gabs[vi]
        deta = reta[vi] - geta[gi]
        dphi = (rphi[vi] - gphi[gi] + np.pi) % (2.0 * np.pi) - np.pi
        dR[vi] = np.hypot(deta, dphi)
        del gi, deta, dphi
    del vi

    e2 = valid & (np.abs(gpdg[gabs]) == 13) & (dR < 0.1)
    n_e2 = int(e2.sum())
    sel = e2 & (gpt[gabs] > 3.0) & (np.abs(geta[gabs]) < 2.5)
    nsel = int(sel.sum())

    # per-step counts (same objects, sequential reporting order)
    m_valid = valid
    m_pdg = m_valid & (np.abs(gpdg[gabs]) == 13)
    m_dr = m_pdg & (dR < 0.1)
    m_pt = m_dr & (gpt[gabs] > 3.0)
    m_eta = m_pt & (np.abs(geta[gabs]) < 2.5)
    assert np.array_equal(m_eta, sel)
    step = counters["step"]
    step["genpartidx_valid"] += int(np.count_nonzero(m_valid))
    step["abs_pdgid_eq_13"] += int(np.count_nonzero(m_pdg))
    step["delta_r_lt_0p1"] += int(np.count_nonzero(m_dr))
    step["gen_pt_gt_3gev"] += int(np.count_nonzero(m_pt))
    step["gen_abs_eta_lt_2p5"] += int(np.count_nonzero(m_eta))
    del m_valid, m_pdg, m_dr, m_pt, m_eta

    counters["n_muon_objects"] += nmu
    counters["n_genpart_objects"] += int(gen_off[-1])
    counters["n_e2_pairs"] += n_e2
    counters["n_events"] += nev
    counters["n_chunks"] += 1

    cat, _diag = T4.categories_of_chunk(gpdg, gstatus, ev_per_gen, nev)
    ev_cat_counts += np.bincount(cat.astype(np.int64), minlength=4)

    if nsel == 0:
        return None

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
    for name in T4.COL_NAMES:
        assert cols[name].dtype == T4.COL_DTYPES[name], (name, cols[name].dtype)

    counters["n_rows"] += nsel
    counters["n_rows_status_ne1"] += int(np.count_nonzero(gst_s != 1))
    counters["n_rows_status_eq1"] += int(np.count_nonzero(gst_s == 1))
    merge_hist(counters["row_gen_status_hist"], hist_dict(gst_s))
    counters["n_rows_dR_ge_0p1"] += int(np.count_nonzero(dR_s >= 0.1))
    dmax = float(dR_s.max())
    dmin = float(dR_s.min())
    counters["dR_max"] = dmax if counters["dR_max"] is None else max(counters["dR_max"], dmax)
    counters["dR_min"] = dmin if counters["dR_min"] is None else min(counters["dR_min"], dmin)
    counters["n_events_with_rows"] += int(np.count_nonzero(cnt_sel > 0))
    counters["n_events_with_two_rows"] += int(np.count_nonzero(cnt_sel == 2))

    for code, name in V7.SPLIT_NAMES.items():
        m = split == code
        split_counts[name] += int(m.sum())
        split_passdxy[name] += int(pass_dxy[m].sum())
    cat_counts += np.bincount((split.astype(np.int64) * 4
                               + cat_sel.astype(np.int64)).ravel(),
                              minlength=12).reshape(3, 4)

    rk = np.divide(gpt_s, rpt_s, out=np.full(nsel, np.nan), where=rpt_s != 0) - 1.0
    rk_chunks.append(rk)
    cell_chunks.append(C.cell_of(gpt_s, geta_s).astype(np.int16))
    pd_chunks.append(np.asarray(pass_dxy))
    return cols


def variant_stats(rk, cells, mask, n_nonfinite_dropped, sample_note):
    v = rk[mask]
    c = cells[mask]
    allst = C.stats(v)
    cl = []
    for i in range(C.N_ETA):
        for j in range(C.N_PT):
            cell = i * C.N_PT + j
            st = C.stats(v[c == cell])
            cl.append({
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
    return {
        "sample": sample_note,
        "n_used": int(allst["N"]),
        "n_nonfinite_dropped": int(n_nonfinite_dropped),
        "all": allst,
        "cells": cl,
        "outside_grid": C.stats(v[c < 0]),
    }


# --------------------------------------------------------------------------- #
# one record
# --------------------------------------------------------------------------- #
def derive_record(rec_spec, out_root, step_events, skip_adler, entry_stop=None):
    t_start = time.time()
    rec = record_meta(rec_spec["record"])
    assert rec["key"] in (rec_spec["file_key"],
                          rec_spec["file_key"] + ".root"), (rec["key"], rec_spec["file_key"])
    out_key = rec_spec["out_key"]
    path = source_path(rec_spec)
    if not os.path.exists(path):
        raise SystemExit("source not found: %s" % path)
    size = os.path.getsize(path)
    assert size == rec["size"], (size, rec["size"])
    out_dir = os.path.join(out_root, out_key)
    os.makedirs(out_dir, exist_ok=True)
    print("[%s] source %s  %.3f GB" % (out_key, path, size / 1e9), flush=True)

    t0 = time.time()
    adler = None if skip_adler else V7.adler32_file(path)
    t_adler = time.time() - t0
    adler_ok = None if skip_adler else (adler == rec["adler32_expected"])
    print("[%s] adler32 %s (%.1f s)"
          % (out_key,
             "skipped" if skip_adler else
             ("OK 0x%08x" % adler if adler_ok else
              "MISMATCH got 0x%08x expected 0x%08x" % (adler, rec["adler32_expected"])),
             t_adler), flush=True)
    if adler_ok is False:
        raise SystemExit("BLOCKED: adler32 mismatch for %s" % path)

    fh = uproot.open(path)
    tree = fh["Events"]
    num_entries = int(tree.num_entries)
    t_open = time.time() - t_start
    print("[%s] tree Events num_entries=%d  open=%.1f s"
          % (out_key, num_entries, t_open), flush=True)

    writer = V7.ShardWriter(out_dir, T4.COL_NAMES)
    counters = counters_new()
    split_counts = {name: 0 for name in V7.SPLIT_CODES}
    split_passdxy = {name: 0 for name in V7.SPLIT_CODES}
    cat_counts = np.zeros((3, 4), dtype=np.int64)
    ev_cat_counts = np.zeros(4, dtype=np.int64)
    rk_chunks, cell_chunks, pd_chunks = [], [], []
    t_read = 0.0
    t_proc = 0.0
    ev0 = 0

    iterator = tree.iterate(list(V7.BRANCHES), entry_start=0,
                            entry_stop=entry_stop, step_size=step_events,
                            library="ak")
    while True:
        t_r0 = time.time()
        try:
            arr = next(iterator)
        except StopIteration:
            break
        t_read += time.time() - t_r0
        t_c0 = time.time()
        cols = process_chunk(arr, ev0, counters, split_counts, split_passdxy,
                             cat_counts, ev_cat_counts, rk_chunks, cell_chunks,
                             pd_chunks)
        if cols is not None:
            writer.add(cols)
        t_proc += time.time() - t_c0
        ev0 += len(arr)
        if counters["n_chunks"] % 5 == 0:
            print("  chunk %3d  events=%d  rows=%d  read=%.0f s  total=%.0f s"
                  % (counters["n_chunks"], ev0, counters["n_rows"], t_read,
                     time.time() - t_start), flush=True)
        del arr, cols
    fh.close()

    writer.close()
    t_total = time.time() - t_start
    write_s = writer.write_s
    t_process = max(0.0, t_proc - write_s)
    counters["n_events"] = ev0
    counters["n_events_read"] = ev0
    counters["tree_num_entries"] = num_entries
    counters["open_s"] = round(t_open, 3)
    counters["read_s"] = round(t_read, 3)
    counters["process_s"] = round(t_process, 3)
    counters["write_s"] = round(write_s, 3)
    counters["total_wall_s"] = round(t_total, 3)
    if entry_stop is not None:
        assert ev0 == min(int(entry_stop), num_entries), (ev0, entry_stop)
    else:
        assert ev0 == num_entries, (ev0, num_entries)

    # ---------------- golden values (ALL rows of the record; split unused) ---
    rk = np.concatenate(rk_chunks) if rk_chunks else np.empty(0, dtype=np.float64)
    cells = (np.concatenate(cell_chunks) if cell_chunks
             else np.empty(0, dtype=np.int16))
    pd = np.concatenate(pd_chunks) if pd_chunks else np.empty(0, dtype=np.uint8)
    assert rk.size == counters["n_rows"] == cells.size == pd.size
    finite = np.isfinite(rk)
    b_mask = pd == 1
    variants = {
        "pass_dxy_all": variant_stats(
            rk, cells, finite, int((~finite).sum()),
            "口径 A: all rows of this record (finite r_k; pass_dxy 0 and 1)"),
        "pass_dxy_eq_1": variant_stats(
            rk, cells, finite & b_mask,
            int(np.count_nonzero((~finite) & b_mask)),
            "口径 B: rows with pass_dxy == 1 (|Muon_dxy| < 0.05 cm); finite r_k"),
    }
    n_rows_total = int(counters["n_rows"])
    n_pass_dxy = int(b_mask.sum())

    golden = {
        "dataset": "sim1235x_muons_full_v1/" + out_key,
        "record": rec_spec["record"],
        "record_key": out_key,
        "source_file_key": rec_spec["file_key"],
        "description": rec_spec["title"],
        "generated_by": "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/t7a_derive_full.py",
        "generated_at_utc": utcnow(),
        "n_rows": {
            "train": int(split_counts["train"]),
            "val": int(split_counts["val"]),
            "test": int(split_counts["test"]),
            "total": n_rows_total,
        },
        "n_rows_pass_dxy": {
            "train": int(split_passdxy["train"]),
            "val": int(split_passdxy["val"]),
            "test": int(split_passdxy["test"]),
            "total": n_pass_dxy,
            "definition": "rows with pass_dxy == 1 (|Muon_dxy| < 0.05 cm); the "
                          "D4 default training sample is pass_dxy == 1",
        },
        "cuts": {
            "A": {"name": "pass_dxy_all",
                  "definition": "all rows; dxy is not cut (口径 A)",
                  "n_rows": n_rows_total},
            "B": {"name": "pass_dxy_eq_1",
                  "definition": "rows with pass_dxy == 1, i.e. |Muon_dxy| < 0.05 cm "
                                "(口径 B)",
                  "n_rows": n_pass_dxy},
            "default_for_g2": "B",
        },
        "n_rows_pass_dxy_fraction": (
            float(n_pass_dxy) / n_rows_total if n_rows_total else None),
        "split_column": {
            "column": "split",
            "dtype": "uint8",
            "encoding": V7.SPLIT_CODES,
            "rule": "test if event % 10 == 0; val if event % 10 == 1; else train",
            "used": False,
            "note": "the full cross-process records are NOT part of the 12353 "
                    "train/val/test split (R3); the column is kept only so that "
                    "the format is identical to sim12353_muons_v1, and no row is "
                    "ever selected or discarded by it",
        },
        "r_k": {
            "definition": "gen_pt / reco_pt - 1",
            "sample": "all rows of this record (no split selection); two calibers: "
                      "A = all rows, B = pass_dxy == 1",
            "samples": variants,
        },
        "evt_gen_category": {
            "encoding": T4.CATEGORIES,
            "rule": "GenPart contains |pdgId| == 15 -> tautau; else at least one "
                    "status-1 mu+ and one status-1 mu- -> mumu; else at least one "
                    "e+ and one e- (both status 1) -> ee; else other",
            "counts_by_split": {
                name: {T4.CAT_NAMES[k]: int(cat_counts[V7.SPLIT_CODES[name], k])
                       for k in range(4)}
                for name in V7.SPLIT_CODES
            },
            "counts_note": "counts are muon-row counts (one selected muon per row); "
                           "the event-level category is repeated on every row of "
                           "the event",
            "n_events_by_category": {T4.CAT_NAMES[k]: int(ev_cat_counts[k])
                                     for k in range(4)},
        },
        "grid": {
            "eta_edges": [float(x) for x in C.ETA_EDGES],
            "pt_edges": [float(x) for x in C.PT_EDGES],
            "cell_index": "eta_bin * 5 + pt_bin, from gen-level pT and |eta|",
            "outside_bucket": "cell index -1 (gen pT 3-3.5 GeV or |eta| 2.4-2.5)",
        },
        "timing": {k: counters[k] for k in
                   ("read_s", "process_s", "write_s", "total_wall_s")},
        "note": "golden values for the FULL cross-process record; med and sigma68 "
                "from t3_common.stats (sigma68 = (q84-q16)/2 over muon rows), "
                "computed on all rows (口径 A) and on pass_dxy == 1 (口径 B). "
                "Re-derived independently from the written npz shards by "
                "code/t7a_prefix_check.py (verify/T7a/J5_prefix_vs_full.json).",
    }
    golden_path = os.path.join(out_dir, "golden_values.json")
    dump_json(golden_path, golden)

    # ---------------- npz row-count self check (independent of the writer) ---
    shard_rows_npz = {}
    for s in writer.shards:
        z = np.load(os.path.join(out_dir, s["file"]), allow_pickle=False)
        n = int(z[z.files[0]].shape[0])
        z.close()
        shard_rows_npz[s["file"]] = n
        assert n == int(s["rows"]), (s["file"], n, s["rows"])
    npz_rows = int(sum(shard_rows_npz.values()))

    # ---------------- manifest ----------------
    total_size = int(sum(s["size_bytes"] for s in writer.shards))
    dl_path = os.path.join(os.path.dirname(path), rec["key"] + ".download.json")
    download = load_json(dl_path) if os.path.exists(dl_path) else None
    ref_man = load_json(REF_MANIFEST)
    manifest = {
        "dataset": "sim1235x_muons_full_v1/" + out_key,
        "record": rec_spec["record"],
        "record_key": out_key,
        "source_file_key": rec_spec["file_key"],
        "description": (
            "Derived paired single-muon dataset from CMS Open Data record %d "
            "(%s). One row per reco muon matched to a GenPart with |pdgId| == 13 "
            "and DeltaR(reco, gen) < 0.1, gen pT > 3 GeV and gen |eta| < 2.5; "
            "dxy is not cut, it is kept as the pass_dxy flag. FULL record: all "
            "events of the local ROOT file downloaded from CERN Open Data "
            "(adler32 verified)."
            % (rec_spec["record"], rec_spec["title"])),
        "generated_by": "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/t7a_derive_full.py",
        "generated_at_utc": golden["generated_at_utc"],
        "source": {
            "uri": rec["uri"],
            "path": os.path.relpath(path, ROOT).replace("\\", "/"),
            "access": "local file (downloaded by code/t7a_download.py; "
                      "resumable, adler32-verified); read with uproot, no EOS / "
                      "no HTTP Range in this step",
            "tree": "Events",
            "size_bytes": int(size),
            "size_matches_inventory": bool(size == rec["size"]),
            "n_events_processed": int(ev0),
            "tree_num_entries": int(num_entries),
            "entry_start": 0,
            "entry_stop": (None if entry_stop is None else int(entry_stop)),
            "entry_range_note": ("full tree" if entry_stop is None else
                                 "TRUNCATED debug run (entry_stop set)"),
            "adler32": None if skip_adler else "0x%08x" % adler,
            "adler32_expected": rec["adler32_hex"],
            "adler32_ok": adler_ok,
            "adler32_s": round(t_adler, 3),
            "download": None if download is None else {
                k: download.get(k) for k in
                ("state", "size_bytes", "adler32", "adler32_ok", "duration_s",
                 "mean_speed_MBps", "attempts", "finished_at_utc")
            },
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
            "gen_status": "no explicit GenPart_status cut (identical to "
                          "code/t4_e3.py which generated sim12353_muons_v1); "
                          "gen_status is stored; rows with status != 1 are "
                          "counted in gen_status_diagnostics",
            "note": "gen_charge = -sign(pdgId); pdgId +13 is mu-.",
            "identical_to": "code/t4_e3.py (sim12353_muons_v1) and "
                            "code/t6_h6_build.py (sim1235x_muons_v1 prefix)",
        },
        "row_meaning": "one selected muon",
        "n_rows": n_rows_total,
        "n_rows_pass_dxy": n_pass_dxy,
        "n_rows_cut_a": n_rows_total,
        "n_rows_cut_b": n_pass_dxy,
        "n_rows_by_split": {name: int(split_counts[name]) for name in V7.SPLIT_CODES},
        "n_rows_pass_dxy_by_split": {name: int(split_passdxy[name])
                                     for name in V7.SPLIT_CODES},
        "n_shards": len(writer.shards),
        "max_rows_per_shard": MAX_ROWS,
        "shards": writer.shards,
        "total_size_bytes": total_size,
        "columns": [{"name": name, "dtype": str(np.dtype(dt)), "level": level}
                    for name, dt, level in T4.COLS],
        "new_columns": NEW_COLUMN_DEFS,
        "evt_gen_category": {
            "encoding": T4.CATEGORIES,
            "rule": "GenPart contains |pdgId| == 15 -> tautau; else at least one "
                    "status-1 mu+ and one status-1 mu- -> mumu; else at least one "
                    "e+ and one e- (both status 1) -> ee; else other",
            "tau_status_choice": "literal task-book rule: ANY GenPart with "
                                 "|pdgId| == 15, no status requirement",
            "electron_status_choice": "status == 1 required for both e+ and e-",
            "counts_by_split": golden["evt_gen_category"]["counts_by_split"],
            "n_events_by_category":
                golden["evt_gen_category"]["n_events_by_category"],
        },
        "split": {
            "column": "split",
            "encoding": V7.SPLIT_CODES,
            "rule": "test if event % 10 == 0; val if event % 10 == 1; else train",
            "used": False,
            "note": "the full cross-process records are not part of the 12353 "
                    "train/val/test split (R3); the column is kept only for "
                    "format compatibility and is not used for evaluation",
        },
        "dtype_note": "gen_pt/gen_eta/gen_phi and reco_pt/reco_eta/reco_phi are "
                      "stored as float64 so that r_k = gen_pt/reco_pt - 1 keeps "
                      "its precision; the remaining reco quantities keep the "
                      "float32 precision of the source branches; dR is float32 "
                      "(selection quantity only); pass_dxy is uint8. event_index/"
                      "run/luminosityBlock are int32, event is int64, other "
                      "indices are int32. Column names, order and dtypes are "
                      "identical to sim12353_muons_v1.",
        "gen_status_diagnostics": {
            "hist_rows": counters["row_gen_status_hist"],
            "n_rows_status_ne1": int(counters["n_rows_status_ne1"]),
            "n_rows_status_eq1": int(counters["n_rows_status_eq1"]),
            "note": "the matched GenPart status histogram over the selected rows; "
                    "no status cut is applied, exactly as in code/t4_e3.py",
        },
        "selection_counts": {
            "n_events_read": int(ev0),
            "n_muon_objects": int(counters["n_muon_objects"]),
            "n_genpart_objects": int(counters["n_genpart_objects"]),
            "steps": {k: int(v) for k, v in counters["step"].items()},
            "n_e2_pairs_abs_pdgid13_and_dR_lt_0p1": int(counters["n_e2_pairs"]),
            "n_rows": n_rows_total,
            "n_events_with_rows": int(counters["n_events_with_rows"]),
            "n_events_with_two_rows": int(counters["n_events_with_two_rows"]),
            "note": "sequential counts: genpartidx_valid -> |pdgId| == 13 -> "
                    "DeltaR < 0.1 -> gen pT > 3 GeV -> gen |eta| < 2.5 (the last "
                    "one is the number of written rows)",
        },
        "changes_vs_12353_v1": {
            "reference_dataset": "D:/otus_program_data/otus_fastsim/datasets/sim12353_muons_v1",
            "reference_generated_by": "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/t4_e3.py",
            "same_selection": True,
            "same_columns_and_dtypes": True,
            "source": "full local ROOT file of record %d (12353 was the full "
                      "local D: file)" % rec_spec["record"],
            "split": "the split column is kept but not used",
            "golden_sample": "all rows (12353 golden used the train split only)",
        },
        "changes_vs_t6_prefix": {
            "prefix_dataset": "D:/otus_program_data/otus_fastsim/datasets/sim1235x_muons_v1/" + out_key,
            "prefix_entry_stop": 2000000,
            "full_entry_stop": None,
            "same_selection_and_columns": True,
            "difference": "this dataset covers every event of the file; the "
                          "prefix dataset covered the first 2,000,000 events, "
                          "read through EOS HTTP Range and never stored locally",
        },
        "self_checks": {
            "sum_shard_rows_eq_n_rows": bool(npz_rows == n_rows_total),
            "split_counts_sum_eq_n_rows": bool(
                sum(split_counts.values()) == n_rows_total),
            "pass_dxy_counts_le_split_counts": bool(all(
                split_passdxy[n] <= split_counts[n] for n in V7.SPLIT_CODES)),
            "category_rows_sum_eq_n_rows": bool(
                int(cat_counts.sum()) == n_rows_total),
            "n_events_read_eq_tree_num_entries": bool(ev0 == num_entries),
            "all_rows_dR_lt_0p1": bool(counters["n_rows_dR_ge_0p1"] == 0),
            "columns_equal_12353_v1": bool(
                [(str(np.dtype(d)), n) for n, d, _lv in T4.COLS]
                == [(c["dtype"], c["name"]) for c in ref_man["columns"]]),
            "source_adler32_ok": adler_ok,
            "n_rows_npz": npz_rows,
            "n_rows_manifest": n_rows_total,
        },
        "golden_values": "golden_values.json",
        "golden_values_sha256": V7.sha256_file(golden_path),
        "timing": {
            "source_adler32_s": round(t_adler, 3),
            "open_s": round(t_open, 3),
            "read_s": counters["read_s"],
            "process_s": counters["process_s"],
            "write_s": counters["write_s"],
            "total_wall_s": counters["total_wall_s"],
            "note": "read_s = wall time waiting for the next chunk (local uproot "
                    "read + decode); write_s = np.savez_compressed + sha256 of "
                    "the shards; process_s = selection/gather + golden "
                    "accumulation = chunk time - write_s; total_wall_s includes "
                    "the source adler32 check, opening the local file and "
                    "writing the JSON files.",
        },
        "environment": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "awkward": ak.__version__,
            "uproot": uproot.__version__,
            "scipy": scipy_version(),
            "step_size_events": int(step_events),
        },
    }
    manifest_path = os.path.join(out_dir, "manifest.json")
    dump_json(manifest_path, manifest)

    print("[%s] done: events=%d rows=%d pass_dxy=%d shards=%d size=%.1f MB "
          "wall=%.0f s (read=%.0f process=%.0f write=%.0f adler=%.0f)"
          % (out_key, ev0, n_rows_total, n_pass_dxy, len(writer.shards),
             total_size / 1e6, t_total, counters["read_s"],
             counters["process_s"], write_s, t_adler), flush=True)
    return {
        "record": rec_spec["record"],
        "key": out_key,
        "source_file_key": rec_spec["file_key"],
        "out_dir": out_dir,
        "n_events": ev0,
        "n_rows": n_rows_total,
        "n_rows_pass_dxy": n_pass_dxy,
        "n_shards": len(writer.shards),
        "total_size_bytes": total_size,
        "manifest": manifest_path,
        "golden": golden_path,
        "adler32_ok": adler_ok,
        "adler32": None if skip_adler else "0x%08x" % adler,
        "manifest_sha256": V7.sha256_file(manifest_path),
        "golden_sha256": manifest["golden_values_sha256"],
        "timing": manifest["timing"],
    }


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def pick_records(spec):
    if not spec or spec == "all":
        return list(RECORDS)
    wanted = [s.strip() for s in str(spec).split(",") if s.strip()]
    out = []
    for w in wanted:
        hit = [r for r in RECORDS
               if str(r["record"]) == w or r["out_key"] == w
               or r["file_key"] == w]
        if not hit:
            raise SystemExit("unknown record %r (known: %s)"
                             % (w, ", ".join(r["out_key"] for r in RECORDS)))
        out.extend(hit)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--record", default=None, help="single record id or key")
    ap.add_argument("--records", default=None,
                    help="comma-separated records/keys, or 'all'")
    ap.add_argument("--out-root", default=OUT_ROOT)
    ap.add_argument("--step-events", type=int, default=STEP_EVENTS)
    ap.add_argument("--entry-stop", type=int, default=None,
                    help="debug only: truncate after N events")
    ap.add_argument("--skip-adler", action="store_true")
    args = ap.parse_args()
    spec = args.records if args.records is not None else args.record
    records = pick_records(spec)
    results = []
    for rec in records:
        results.append(derive_record(rec, args.out_root, args.step_events,
                                     args.skip_adler, args.entry_stop))
    print("SUMMARY:", json.dumps(results, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
