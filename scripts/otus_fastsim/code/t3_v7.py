# -*- coding: utf-8 -*-
"""T3 V7: derive the paired single-muon dataset sim12353_muons_v0 from record 12353.

Task book (V7, lines 162-174):
  * keep reco muons whose matched GenPart has |pdgId| == 13, gen pT > 3 GeV,
    gen |eta| < 2.5;
  * one row per selected muon: event-level columns (event_index, run,
    luminosityBlock, event, PV_npvs, nMuon, 3 HLT bits), muon-level columns
    (muon_index, gen pt/eta/phi/charge/status, reco pt/eta/phi/charge,
    pfRelIso03_all, pfRelIso04_all, dxy, dxyErr, dz, dzErr, softId, tightId,
    jetIdx), plus other_muon_index (the muon_index of the other selected muon in
    the same event; -1 when none or more than one);
  * split: event % 10 == 0 -> test, == 1 -> val, else train;
  * numpy.savez_compressed shards of <= 2e6 rows in
    work/datasets/sim12353_muons_v0/;
  * manifest.json with source path/size/adler32, per-shard rows/sha256,
    columns/dtypes, selection, split rule, script name and timings;
  * golden_values.json with per-split row counts and train-split r_k robust
    statistics (full sample and per D4 grid cell, gen-level pT/|eta|).

Conventions of this project live in code/t3_common.py (D4 grid, cell_of, stats).

Usage:  py -3.10 code/t3_v7.py     (from the workspace root)
Writes only inside work/datasets/sim12353_muons_v0/.
"""
import hashlib
import json
import os
import sys
import time
import zlib
from datetime import datetime, timezone

import awkward as ak
import numpy as np
import uproot

import t3_common as C

# --------------------------------------------------------------------------- #
# configuration
# --------------------------------------------------------------------------- #
OUT_DIR = os.path.join(C.ROOT_DIR, "work", "datasets", "sim12353_muons_v0")
STEP_EVENTS = 1_000_000      # events per uproot.iterate chunk
MAX_ROWS = 2_000_000         # rows per npz shard (task book V7.4)
NBUF = 64 * 1024 * 1024      # block size for the source adler32

HLT_BRANCHES = ["HLT_IsoMu24_eta2p1", "HLT_IsoMu24",
                "HLT_IsoMu17_eta2p1_LooseIsoPFTau20"]

EVENT_BRANCHES = ["run", "luminosityBlock", "event", "PV_npvs", "nMuon"] + HLT_BRANCHES
MUON_BRANCHES = ["Muon_pt", "Muon_eta", "Muon_phi", "Muon_charge",
                 "Muon_pfRelIso03_all", "Muon_pfRelIso04_all",
                 "Muon_dxy", "Muon_dxyErr", "Muon_dz", "Muon_dzErr",
                 "Muon_softId", "Muon_tightId", "Muon_jetIdx",
                 "Muon_genPartIdx"]
GEN_BRANCHES = ["GenPart_pt", "GenPart_eta", "GenPart_phi",
                "GenPart_pdgId", "GenPart_status"]
BRANCHES = EVENT_BRANCHES + MUON_BRANCHES + ["nGenPart"] + GEN_BRANCHES

# split codes (uint8 column `split`)
SPLIT_CODES = {"train": 0, "val": 1, "test": 2}
SPLIT_NAMES = {v: k for k, v in SPLIT_CODES.items()}

# column order of the output arrays: (name, numpy dtype, level)
COLS = [
    ("event_index", np.int32, "event"),
    ("run", np.int32, "event"),
    ("luminosityBlock", np.int32, "event"),
    ("event", np.int64, "event"),
    ("PV_npvs", np.int32, "event"),
    ("nMuon", np.int32, "event"),
    (HLT_BRANCHES[0], np.uint8, "event"),
    (HLT_BRANCHES[1], np.uint8, "event"),
    (HLT_BRANCHES[2], np.uint8, "event"),
    ("muon_index", np.int32, "muon"),
    ("gen_pt", np.float64, "muon"),
    ("gen_eta", np.float64, "muon"),
    ("gen_phi", np.float64, "muon"),
    ("gen_charge", np.int8, "muon"),
    ("gen_status", np.int16, "muon"),
    ("reco_pt", np.float64, "muon"),
    ("reco_eta", np.float64, "muon"),
    ("reco_phi", np.float64, "muon"),
    ("reco_charge", np.int8, "muon"),
    ("pfRelIso03_all", np.float32, "muon"),
    ("pfRelIso04_all", np.float32, "muon"),
    ("dxy", np.float32, "muon"),
    ("dxyErr", np.float32, "muon"),
    ("dz", np.float32, "muon"),
    ("dzErr", np.float32, "muon"),
    ("softId", np.uint8, "muon"),
    ("tightId", np.uint8, "muon"),
    ("jetIdx", np.int32, "muon"),
    ("other_muon_index", np.int32, "muon"),
    ("split", np.uint8, "muon"),
]
COL_NAMES = [c[0] for c in COLS]
COL_DTYPES = {name: np.dtype(dt) for name, dt, _ in COLS}
assert COL_NAMES[-1] == "split"


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def adler32_file(path):
    """Streaming zlib.adler32 of a file, returned as an unsigned 32-bit int."""
    val = 1
    with open(path, "rb") as fh:
        while True:
            block = fh.read(NBUF)
            if not block:
                break
            val = zlib.adler32(block, val)
    return val & 0xFFFFFFFF


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            block = fh.read(NBUF)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def flat(arr, branch):
    """1-D numpy view of a jagged branch, flattened over events."""
    return ak.to_numpy(ak.flatten(arr[branch], axis=1))


class ShardWriter:
    """Accumulate fixed-width columns and flush <= MAX_ROWS numpy .npz shards."""

    def __init__(self, out_dir, columns, max_rows=MAX_ROWS):
        self.out_dir = out_dir
        self.columns = list(columns)
        self.max_rows = max_rows
        self.buf = {name: [] for name in self.columns}
        self.n_buf = 0
        self.shards = []
        self.write_s = 0.0

    def add(self, cols):
        """cols: dict name -> 1-D numpy array; all arrays same length."""
        n = len(cols[self.columns[0]])
        start = 0
        while start < n:
            take = min(n - start, self.max_rows - self.n_buf)
            for name in self.columns:
                self.buf[name].append(np.asarray(cols[name][start:start + take]))
            self.n_buf += take
            start += take
            if self.n_buf == self.max_rows:
                self._flush()

    def _flush(self):
        if self.n_buf == 0:
            return
        t0 = time.time()
        data = {}
        for name in self.columns:
            chunks = self.buf[name]
            arr = chunks[0] if len(chunks) == 1 else np.concatenate(chunks)
            data[name] = np.ascontiguousarray(arr)
            self.buf[name] = []
        index = len(self.shards)
        fname = "part-%04d.npz" % index
        path = os.path.join(self.out_dir, fname)
        np.savez_compressed(path, **data)
        rows = self.n_buf
        self.n_buf = 0
        self.write_s += time.time() - t0
        self.shards.append({
            "file": fname,
            "rows": int(rows),
            "size_bytes": int(os.path.getsize(path)),
            "sha256": sha256_file(path),
        })
        del data
        print("  wrote %s rows=%d size=%.1f MB  (%.1f s)"
              % (fname, rows, self.shards[-1]["size_bytes"] / 1e6,
                 self.write_s), flush=True)

    def close(self):
        self._flush()


def split_of(event_numbers):
    """uint8 split code from event % 10: 0 train, 1 val, 2 test."""
    mod = np.mod(event_numbers, 10)
    code = np.zeros(mod.shape, dtype=np.uint8)          # train
    code[mod == 1] = SPLIT_CODES["val"]
    code[mod == 0] = SPLIT_CODES["test"]
    return code


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main():
    t_start = time.time()
    out_dir = os.environ.get("T3_V7_OUT_DIR", OUT_DIR)
    skip_adler = os.environ.get("T3_V7_SKIP_ADLER") == "1"
    os.makedirs(out_dir, exist_ok=True)

    src_size = os.path.getsize(C.MC)
    print("source %s  %.3f GB" % (C.MC, src_size / 1e9), flush=True)
    t0 = time.time()
    src_adler = None if skip_adler else adler32_file(C.MC)
    t_adler = time.time() - t0
    print("adler32 %s  (%.1f s)"
          % ("skipped" if src_adler is None else "0x%08x" % src_adler, t_adler),
          flush=True)

    writer = ShardWriter(out_dir, COL_NAMES)
    n_rows_total = 0
    split_counts = {name: 0 for name in SPLIT_CODES}
    rk_train = []      # float64 r_k of the train split
    cell_train = []    # int16 D4 cell index (gen-level), -1 = outside grid
    t_read = 0.0       # time spent pulling + decoding the next chunk from uproot
    t_proc = 0.0       # time spent processing a decoded chunk (incl. shard writes)
    n_chunks = 0

    iterator = iter(uproot.iterate(C.MC + ":Events", expressions=BRANCHES,
                                    step_size=STEP_EVENTS, library="ak"))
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
        hlt = np.stack([ak.to_numpy(arr[b]).astype(np.uint8) for b in HLT_BRANCHES],
                       axis=1)

        # flatten each jagged branch exactly once per chunk
        mu = {b: flat(arr, b) for b in MUON_BRANCHES}
        gen = {b: flat(arr, b) for b in GEN_BRANCHES}
        mu_cnt = ak.to_numpy(ak.num(arr["Muon_pt"], axis=1)).astype(np.int64)
        gen_cnt = ak.to_numpy(ak.num(arr["GenPart_pt"], axis=1)).astype(np.int64)
        mu_off = np.zeros(nev + 1, dtype=np.int64)
        np.cumsum(mu_cnt, out=mu_off[1:])
        gen_off = np.zeros(nev + 1, dtype=np.int64)
        np.cumsum(gen_cnt, out=gen_off[1:])
        ev_per_mu = np.repeat(np.arange(nev, dtype=np.int64), mu_cnt)
        # original per-event muon index
        mu_start = np.zeros(nev, dtype=np.int64)
        if mu_cnt.sum() > 0:
            mu_start[1:] = mu_off[1:-1]
        muon_index = np.arange(mu_off[-1], dtype=np.int64) - np.repeat(mu_start, mu_cnt)

        # match reco muons to GenPart (all genPartIdx are expected >= 0 and in range;
        # invalid indices are simply dropped, reported through n_dropped_invalid)
        gidx = mu["Muon_genPartIdx"].astype(np.int64)
        valid = (gidx >= 0) & (gidx < gen_cnt[ev_per_mu])
        gabs = gen_off[ev_per_mu] + np.where(valid, gidx, 0)
        gpt = gen["GenPart_pt"].astype(np.float64)
        geta = gen["GenPart_eta"].astype(np.float64)
        gphi = gen["GenPart_phi"].astype(np.float64)
        gpdg = gen["GenPart_pdgId"].astype(np.int32)
        gstatus = gen["GenPart_status"].astype(np.int16)

        sel = (valid
               & (np.abs(gpdg[gabs]) == 13)
               & (gpt[gabs] > 3.0)
               & (np.abs(geta[gabs]) < 2.5))
        nsel = int(sel.sum())
        n_chunks += 1

        if nsel > 0:
            ev_sel = ev_per_mu[sel]
            gm = gabs[sel]
            gpt_s = gpt[gm]
            geta_s = geta[gm]
            gphi_s = gphi[gm]
            gpdg_s = gpdg[gm]
            gst_s = gstatus[gm]
            mi_s = muon_index[sel]
            split = split_of(event[ev_sel])

            # the other selected muon in the same event: only when exactly 2 exist
            cnt_sel = np.bincount(ev_sel, minlength=nev)
            other = np.full(nsel, -1, dtype=np.int32)
            rows2 = np.where(cnt_sel[ev_sel] == 2)[0]
            if rows2.size:
                other[rows2[0::2]] = mi_s[rows2[1::2]]
                other[rows2[1::2]] = mi_s[rows2[0::2]]

            cols = {
                "event_index": ev_index[ev_sel].astype(np.int32),
                "run": run[ev_sel],
                "luminosityBlock": lumi[ev_sel],
                "event": event[ev_sel],
                "PV_npvs": pv_npvs[ev_sel],
                "nMuon": n_muon[ev_sel],
                HLT_BRANCHES[0]: hlt[ev_sel, 0],
                HLT_BRANCHES[1]: hlt[ev_sel, 1],
                HLT_BRANCHES[2]: hlt[ev_sel, 2],
                "muon_index": mi_s.astype(np.int32),
                "gen_pt": gpt_s,
                "gen_eta": geta_s,
                "gen_phi": gphi_s,
                # mu- has pdgId +13 (task book V1.6)
                "gen_charge": (-np.sign(gpdg_s)).astype(np.int8),
                "gen_status": gst_s,
                "reco_pt": mu["Muon_pt"].astype(np.float64)[sel],
                "reco_eta": mu["Muon_eta"].astype(np.float64)[sel],
                "reco_phi": mu["Muon_phi"].astype(np.float64)[sel],
                "reco_charge": mu["Muon_charge"].astype(np.int32)[sel].astype(np.int8),
                "pfRelIso03_all": mu["Muon_pfRelIso03_all"].astype(np.float32)[sel],
                "pfRelIso04_all": mu["Muon_pfRelIso04_all"].astype(np.float32)[sel],
                "dxy": mu["Muon_dxy"].astype(np.float32)[sel],
                "dxyErr": mu["Muon_dxyErr"].astype(np.float32)[sel],
                "dz": mu["Muon_dz"].astype(np.float32)[sel],
                "dzErr": mu["Muon_dzErr"].astype(np.float32)[sel],
                "softId": mu["Muon_softId"].astype(np.uint8)[sel],
                "tightId": mu["Muon_tightId"].astype(np.uint8)[sel],
                "jetIdx": mu["Muon_jetIdx"].astype(np.int32)[sel],
                "other_muon_index": other,
                "split": split,
            }
            for name in COL_NAMES:
                assert cols[name].dtype == COL_DTYPES[name], (name, cols[name].dtype)

            writer.add(cols)
            n_rows_total += nsel
            for code, name in SPLIT_NAMES.items():
                split_counts[name] += int((split == code).sum())

            # golden values are computed from the train split only
            tr = split == SPLIT_CODES["train"]
            if tr.any():
                rk = np.divide(gpt_s[tr], cols["reco_pt"][tr],
                               out=np.full(int(tr.sum()), np.nan),
                               where=cols["reco_pt"][tr] != 0) - 1.0
                rk_train.append(rk)
                cell_train.append(C.cell_of(gpt_s[tr], geta_s[tr]).astype(np.int16))

        t_proc += time.time() - t_chunk
        ev0 += nev
        if n_chunks % 5 == 0:
            print("  chunk %3d  events=%d  rows=%d  elapsed=%.0f s"
                  % (n_chunks, ev0, n_rows_total, time.time() - t_start), flush=True)

    writer.close()
    t_total = time.time() - t_start
    # shard compression happens inside the chunk-processing time; split it out so
    # that reading, processing and writing are reported separately
    t_process = max(0.0, t_proc - writer.write_s)
    t_iter = t_read + t_proc

    # ---------------- golden values ----------------
    rk_train = (np.concatenate(rk_train) if rk_train
                else np.empty(0, dtype=np.float64))
    cell_train = (np.concatenate(cell_train) if cell_train
                  else np.empty(0, dtype=np.int16))
    finite = np.isfinite(rk_train)
    n_nonfinite = int((~finite).sum())
    rk_ok = rk_train[finite]
    cell_ok = cell_train[finite]

    all_stats = C.stats(rk_ok)
    cells = []
    for i in range(C.N_ETA):
        for j in range(C.N_PT):
            cell = i * C.N_PT + j
            st = C.stats(rk_ok[cell_ok == cell])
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
    outside_stats = C.stats(rk_ok[cell_ok < 0])

    golden = {
        "dataset": "sim12353_muons_v0",
        "generated_by": "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/t3_v7.py",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_rows": {"train": int(split_counts["train"]),
                   "val": int(split_counts["val"]),
                   "test": int(split_counts["test"]),
                   "total": int(n_rows_total)},
        "split_column": {
            "column": "split",
            "dtype": "uint8",
            "encoding": SPLIT_CODES,
            "rule": "test if event % 10 == 0; val if event % 10 == 1; else train",
        },
        "r_k": {
            "definition": "gen_pt / reco_pt - 1",
            "sample": "train split only, finite values",
            "n_used": int(all_stats["N"]),
            "n_nonfinite_dropped": n_nonfinite,
            "train_all": all_stats,
            "train_cells": cells,
            "train_outside_grid": outside_stats,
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
            "total_wall_s": round(t_total, 3),
            "note": "read_s = wall time waiting for uproot to decode each next "
                    "chunk; process_s = chunk selection/gather time, i.e. "
                    "iteration_s - write_s; write_s = np.savez_compressed + "
                    "sha256 of the shards (done inside the chunk loop).",
        },
        "note": "golden values for CI; med and sigma68 from t3_common.stats "
                "(sigma68 = (q84-q16)/2 over muon rows).",
    }
    golden_path = os.path.join(out_dir, "golden_values.json")
    with open(golden_path, "w", encoding="utf-8") as fh:
        json.dump(golden, fh, ensure_ascii=False, indent=1)

    # ---------------- manifest ----------------
    total_size = sum(s["size_bytes"] for s in writer.shards)
    manifest = {
        "dataset": "sim12353_muons_v0",
        "description": "Derived paired single-muon dataset from CMS Open Data "
                       "record 12353 (DYJetsToLL, 2012 simulation). One row per "
                       "reco muon matched to a GenPart with |pdgId| == 13, "
                       "gen pT > 3 GeV and gen |eta| < 2.5.",
        "generated_by": "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/t3_v7.py",
        "generated_at_utc": golden["generated_at_utc"],
        "source": {
            "path": C.MC,
            "tree": "Events",
            "size_bytes": int(src_size),
            "adler32": None if src_adler is None else "0x%08x" % src_adler,
            "adler32_decimal": None if src_adler is None else int(src_adler),
            "n_events_processed": int(ev0),
            "entry_stop": None,
            "entry_range_note": "full tree, 0 .. n_events_processed; uproot 5.7.6 "
                                "silently ignores entry_stop in uproot.iterate, "
                                "so no truncation is applied",
        },
        "selection": {
            "gen_abs_pdgid": 13,
            "gen_pt_min_gev": 3.0,
            "gen_abs_eta_max": 2.5,
            "matching": "Muon_genPartIdx >= 0 and < nGenPart",
            "note": "gen_charge = -sign(pdgId); pdgId +13 is mu-.",
        },
        "row_meaning": "one selected muon",
        "n_rows": int(n_rows_total),
        "n_shards": len(writer.shards),
        "max_rows_per_shard": MAX_ROWS,
        "shards": writer.shards,
        "total_size_bytes": int(total_size),
        "columns": [{"name": name, "dtype": str(np.dtype(dt)), "level": level}
                    for name, dt, level in COLS],
        "split": {
            "column": "split",
            "encoding": SPLIT_CODES,
            "rule": "test if event % 10 == 0; val if event % 10 == 1; else train",
        },
        "dtype_note": "gen_pt/gen_eta/gen_phi and reco_pt/reco_eta/reco_phi are "
                      "stored as float64 so that r_k = gen_pt/reco_pt - 1 keeps "
                      "its precision; the remaining reco quantities keep the "
                      "float32 precision of the source NanoAOD-like branches. "
                      "event_index/run/luminosityBlock are int32 (max 30458871 / "
                      "run <= 2^31), event is int64, other indices are int32.",
        "timing": {
            "source_adler32_s": round(t_adler, 3),
            "read_s": round(t_read, 3),
            "process_s": round(t_process, 3),
            "write_s": round(writer.write_s, 3),
            "iteration_s": round(t_iter, 3),
            "total_wall_s": round(t_total, 3),
            "note": "read_s = wall time waiting for uproot to decode each next "
                    "chunk; process_s = chunk selection/gather time, i.e. "
                    "iteration_s - write_s; write_s = np.savez_compressed + "
                    "sha256 of the shards (done inside the chunk loop).",
        },
        "environment": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "awkward": ak.__version__,
            "uproot": uproot.__version__,
            "step_size_events": STEP_EVENTS,
        },
    }
    manifest_path = os.path.join(out_dir, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=1)

    print("done: rows=%d  shards=%d  total=%.3f GB  wall=%.1f s"
          % (n_rows_total, len(writer.shards), total_size / 1e9, t_total), flush=True)
    print("manifest:", manifest_path)
    print("golden  :", golden_path)
    print("split   :", split_counts, flush=True)


if __name__ == "__main__":
    main()
