#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""T6 H6 phase 1: cross-process muon subsets from CMS Open Data records
12354 (TTbar) and 12355/12356/12357 (W1/2/3JetsToLNu).

Task book H6 (docs/OTUS_FASTSIM_T6_P2_B0_AND_METRICS_FOR_DEEPSEEK_2026-11-06.md):
  * read the first 2,000,000 events of each record through the EOS HTTPS Range
    reader (code/eos_remote.py, read-only, verify=False; the source root file is
    never written to disk);
  * reproduce the selection and the columns of work/datasets/sim12353_muons_v1
    EXACTLY (code/t4_e3.py, imported not modified): |GenPart_pdgId| == 13 with
    Muon_genPartIdx >= 0, DeltaR(reco, gen) < 0.1, gen pT > 3 GeV,
    gen |eta| < 2.5; the split column is kept (event % 10) but is not used for
    these subsets (H6 subsets are not part of the 12353 split, R3);
  * write work/datasets/sim1235x_muons_v1/<record>/part-????.npz (<= 2e6 rows
    per shard, V7.ShardWriter), manifest.json and golden_values.json (row
    counts, r_k med/sigma68 for the full sample and per D4 cell, pass_dxy all
    and pass_dxy == 1);
  * independent self checks (npz vs manifest, golden recomputed from npz,
    DeltaR/pass_dxy/split/charge_match invariants, 20 events re-read from EOS
    and compared with the written rows) and verify/T6/H6_dataset_build.json with
    transfer sizes / request counts / timings / selection step counts.

The dataset itself keeps every selected row (no dxy cut); pass_dxy == 1 is the
default metric sample (口径 B), applied downstream.

Usage (from the workspace root, system Python with uproot/awkward):
    py -3.10 code\t6_h6_build.py                       # build + check all records
    py -3.10 code\t6_h6_build.py --records 12354       # one record
    py -3.10 code\t6_h6_build.py --probe 200000 --records 12354   # no writes
    py -3.10 code\t6_h6_build.py --check-only          # recheck existing output
"""
import argparse
import json
import os
import subprocess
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
from eos_remote import ByteCounter, RangeFile, uri_to_https   # noqa: E402

# --------------------------------------------------------------------------- #
# configuration
# --------------------------------------------------------------------------- #
ROOT = C.ROOT_DIR
OUT_ROOT = os.path.join(ROOT, "work", "datasets", "sim1235x_muons_v1")
VERIFY_T6 = os.path.join(ROOT, "verify", "T6")
BUILD_JSON = os.path.join(VERIFY_T6, "H6_dataset_build.json")
REF_DIR = os.path.join(ROOT, "work", "datasets", "sim12353_muons_v1")
REF_MANIFEST = os.path.join(REF_DIR, "manifest.json")
REF_GOLDEN = os.path.join(REF_DIR, "golden_values.json")

DEFAULT_ENTRY_STOP = 2_000_000      # events per record (task book H6.1)
STEP_EVENTS = V7.STEP_EVENTS        # 1e6 events per uproot chunk, as t4_e3
SPOT_ROWS = 20                      # events re-read from EOS for the spot check
SEED = 20261106                     # R5
OUTPUT_BUDGET_BYTES = 2 * 1024 ** 3  # R9: the H6 subsets together <= 2 GB

# record table: EOS URI + size taken from the D3 scan of these records
# (data_inventory/raw/D3_record<id>_scan.json, file_uri / size_bytes)
RECORDS = [
    {
        "record": 12354,
        "key": "12354_TTbar",
        "title": "TTbar dataset in reduced NanoAOD format for education and outreach",
        "uri": "root://eospublic.cern.ch//eos/opendata/cms/derived-data/"
               "AOD2NanoAODOutreachTool/TTbar.root",
        "size_bytes": 3528995041,
    },
    {
        "record": 12355,
        "key": "12355_W1JetsToLNu",
        "title": "W1JetsToLNu dataset in reduced NanoAOD format for education "
                 "and outreach",
        "uri": "root://eospublic.cern.ch//eos/opendata/cms/derived-data/"
               "AOD2NanoAODOutreachTool/W1JetsToLNu.root",
        "size_bytes": 10731401995,
    },
    {
        "record": 12356,
        "key": "12356_W2JetsToLNu",
        "title": "W2JetsToLNu dataset in reduced NanoAOD format for education "
                 "and outreach",
        "uri": "root://eospublic.cern.ch//eos/opendata/cms/derived-data/"
               "AOD2NanoAODOutreachTool/W2JetsToLNu.root",
        "size_bytes": 12161887620,
    },
    {
        "record": 12357,
        "key": "12357_W3JetsToLNu",
        "title": "W3JetsToLNu dataset in reduced NanoAOD format for education "
                 "and outreach",
        "uri": "root://eospublic.cern.ch//eos/opendata/cms/derived-data/"
               "AOD2NanoAODOutreachTool/W3JetsToLNu.root",
        "size_bytes": 6544850738,
    },
]

# branches re-read for the EOS spot check (no HLT / isolation: not needed)
SPOT_BRANCHES = ["run", "event", "Muon_pt", "Muon_eta", "Muon_phi",
                 "Muon_charge", "Muon_genPartIdx", "GenPart_pt", "GenPart_eta",
                 "GenPart_phi", "GenPart_pdgId", "GenPart_status"]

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


def sha256_file(path):
    return V7.sha256_file(path)


def repo_head():
    try:
        out = subprocess.check_output(
            ["git", "-C", os.path.join(ROOT, "repo"), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL)
        return out.decode().strip()
    except Exception:
        return None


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


def pick_records(spec):
    if not spec:
        return list(RECORDS)
    wanted = [s.strip() for s in str(spec).split(",") if s.strip()]
    out = []
    for w in wanted:
        hit = [r for r in RECORDS if str(r["record"]) == w or r["key"] == w]
        if not hit:
            raise SystemExit("unknown record %r (known: %s)"
                             % (w, ", ".join(r["key"] for r in RECORDS)))
        out.extend(hit)
    return out
# --------------------------------------------------------------------------- #
# read-ahead wrapper: the EOS Range endpoint costs ~0.5 s per request, so a
# basket-by-basket read (range 2e6 events * ~27 branches) is latency bound.
# PrefetchFile keeps the request count low by reading ahead in large contiguous
# blocks while uproot walks a branch's baskets in order; random jumps (metadata,
# another branch) fall back to an exact read.
# --------------------------------------------------------------------------- #
class PrefetchFile:
    """Seekable read-only file object served by RangeFile with read-ahead."""

    def __init__(self, url, counter=None, prefetch=8 << 20, min_seq=1 << 15):
        self._rf = RangeFile(url, counter)
        self.counter = self._rf.counter
        self.size = self._rf.size
        self.url = url
        self.prefetch = int(prefetch)
        self.min_seq = int(min_seq)
        self._buf = b""
        self._buf_start = 0
        self._last_end = -1
        self._pos = 0
        self.served_bytes = 0
        self.n_prefetch_reads = 0
        self.n_exact_reads = 0
        self.n_buffer_hits = 0

    def seek(self, pos, whence=0):
        if whence == 0:
            self._pos = int(pos)
        elif whence == 1:
            self._pos = int(self._pos + pos)
        else:
            self._pos = int(self.size + pos)
        return self._pos

    def tell(self):
        return self._pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self._pos
        n = int(n)
        if n == 0 or self._pos >= self.size:
            return b""
        start = self._pos
        off = start - self._buf_start
        if 0 <= off and off + n <= len(self._buf):
            self.n_buffer_hits += 1
            self._pos = start + n
            self._last_end = self._pos
            self.served_bytes += n
            return self._buf[off:off + n]
        sequential = start == self._last_end
        if sequential and n >= self.min_seq:
            fetch = max(n, self.prefetch)
            self.n_prefetch_reads += 1
        else:
            fetch = n
            self.n_exact_reads += 1
        fetch = min(fetch, self.size - start)
        self._rf.seek(start)
        data = self._rf.read(fetch)
        self._buf = data
        self._buf_start = start
        out = data[:n]
        self._pos = start + len(out)
        self._last_end = self._pos
        self.served_bytes += len(out)
        return out

    def read_ahead_stats(self):
        fetched = self.counter.bytes
        return {
            "prefetch_bytes": self.prefetch,
            "fetched_bytes": int(fetched),
            "served_bytes": int(self.served_bytes),
            "wasted_bytes": int(fetched - self.served_bytes),
            "requests": int(self.counter.requests),
            "n_prefetch_reads": int(self.n_prefetch_reads),
            "n_exact_reads": int(self.n_exact_reads),
            "n_buffer_hits": int(self.n_buffer_hits),
            "note": "fetched = bytes on the wire (ByteCounter); served = bytes "
                    "returned to uproot; wasted = fetched - served (read-ahead "
                    "that uproot did not consume)",
        }


class BlockCacheFile:
    """Seekable read-only file object served by RangeFile with an aligned block
    cache.

    The reduced-NanoAOD file interleaves the per-branch baskets of one event
    cluster, so uproot reads ~128 kB baskets at quasi-random offsets: one HTTP
    Range request per basket is latency bound (~0.5 s).  Reading 8 MiB aligned
    blocks instead turns a whole chunk's basket region into a handful of
    requests; a block that is fetched but not (fully) used simply counts as
    wasted bytes in the manifest.
    """

    def __init__(self, url, counter=None, block=8 << 20, keep=3):
        self._rf = RangeFile(url, counter)
        self.counter = self._rf.counter
        self.size = self._rf.size
        self.url = url
        self.block = int(block)
        self.keep = max(1, int(keep))
        self._cache = []          # [(block_start, bytes)] most recent last
        self._pos = 0
        self.served_bytes = 0
        self.n_block_fetches = 0
        self.n_exact_reads = 0
        self.n_block_hits = 0

    def seek(self, pos, whence=0):
        if whence == 0:
            self._pos = int(pos)
        elif whence == 1:
            self._pos = int(self._pos + pos)
        else:
            self._pos = int(self.size + pos)
        return self._pos

    def tell(self):
        return self._pos

    def _lookup(self, start, n):
        for bs, data in reversed(self._cache):
            off = start - bs
            if 0 <= off and off + n <= len(data):
                return data[off:off + n]
        return None

    def _fetch(self, start, n):
        end = min(start + n, self.size)
        self._rf.seek(start)
        data = self._rf.read(end - start)
        self._cache.append((start, data))
        if len(self._cache) > self.keep:
            self._cache.pop(0)
        self.n_block_fetches += 1
        return data

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self._pos
        n = int(n)
        if n == 0 or self._pos >= self.size:
            return b""
        start = self._pos
        hit = self._lookup(start, n)
        if hit is not None:
            self.n_block_hits += 1
            self._pos = start + n
            self.served_bytes += n
            return hit
        if n > self.block:
            data = self._fetch(start, n)
            self.n_exact_reads += 1
            out = data[:n]
        else:
            bs = (start // self.block) * self.block
            data = self._fetch(bs, self.block)
            off = start - bs
            out = data[off:off + n]
            if len(out) < n:          # last block of the file
                self._rf.seek(start + len(out))
                out += self._rf.read(n - len(out))
        self._pos = start + len(out)
        self.served_bytes += len(out)
        return out

    def read_ahead_stats(self):
        fetched = self.counter.bytes
        return {
            "mode": "aligned_block_cache",
            "block_bytes": self.block,
            "cache_blocks": self.keep,
            "fetched_bytes": int(fetched),
            "served_bytes": int(self.served_bytes),
            "wasted_bytes": int(fetched - self.served_bytes),
            "requests": int(self.counter.requests),
            "n_block_fetches": int(self.n_block_fetches),
            "n_exact_reads": int(self.n_exact_reads),
            "n_block_hits": int(self.n_block_hits),
            "note": "fetched = bytes on the wire (ByteCounter); served = bytes "
                    "returned to uproot; wasted = fetched - served (aligned "
                    "blocks fetched for the interleaved basket layout)",
        }


# --------------------------------------------------------------------------- #
# chunk selection (identical to code/t4_e3.py main(), lines 205-377)
# --------------------------------------------------------------------------- #
def counters_new():
    return {
        "n_events": 0,
        "n_chunks": 0,
        "n_muon_objects": 0,
        "n_genpart_objects": 0,
        "step": {
            "genpartidx_valid": 0,       # Muon_genPartIdx in [0, nGenPart)
            "abs_pdgid_eq_13": 0,        # ... and |GenPart_pdgId| == 13
            "delta_r_lt_0p1": 0,         # ... and DeltaR(reco, gen) < 0.1
            "gen_pt_gt_3gev": 0,         # ... and gen pT > 3 GeV
            "gen_abs_eta_lt_2p5": 0,     # ... and gen |eta| < 2.5  (== v1 rows)
        },
        "n_e2_pairs": 0,                 # |pdgId| == 13 and dR < 0.1 (T4 E2)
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
    dict (or None when the chunk has no selected muon).  All accumulators are
    updated in place."""
    nev = len(arr)
    ev_index = np.arange(ev0, ev0 + nev, dtype=np.int64)
    run = ak.to_numpy(arr["run"]).astype(np.int32)
    lumi = ak.to_numpy(arr["luminosityBlock"]).astype(np.int32)
    event = ak.to_numpy(arr["event"]).astype(np.int64)
    pv_npvs = ak.to_numpy(arr["PV_npvs"]).astype(np.int32)
    n_muon = ak.to_numpy(arr["nMuon"]).astype(np.int32)
    hlt = np.stack([ak.to_numpy(arr[b]).astype(np.uint8)
                    for b in V7.HLT_BRANCHES], axis=1)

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

    # pairing: Muon_genPartIdx -> GenPart, exactly as T3 V7 / T4 E3
    gidx = mu["Muon_genPartIdx"].astype(np.int64)
    valid = (gidx >= 0) & (gidx < gen_cnt[ev_per_mu])
    gabs = gen_off[ev_per_mu] + np.where(valid, gidx, 0)

    # DeltaR(reco, gen) in float64, dPhi folded to (-pi, pi]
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

    # T4 E2 sample: |pdgId| == 13 and dR < 0.1, no other cut
    e2 = valid & (np.abs(gpdg[gabs]) == 13) & (dR < 0.1)
    n_e2 = int(e2.sum())
    # T4 E3: E2 sample + gen acceptance (this is the v1 row selection)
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
    if counters["dR_max"] is None:
        counters["dR_max"] = dmax
    else:
        counters["dR_max"] = max(counters["dR_max"], dmax)
    if counters["dR_min"] is None:
        counters["dR_min"] = dmin
    else:
        counters["dR_min"] = min(counters["dR_min"], dmin)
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


# --------------------------------------------------------------------------- #
# stats (same definitions as t3_common.stats / T6_INTERFACES)
# --------------------------------------------------------------------------- #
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
        "outside_grid": stats_dict(v[c < 0]),
    }


def stats_dict(v):
    return C.stats(v)
# --------------------------------------------------------------------------- #
# build one record
# --------------------------------------------------------------------------- #
def build_record(rec, out_root, entry_stop, step_events, overwrite=False,
                 dry_run=False, prefetch=8 << 20):
    t_start = time.time()
    https_url = uri_to_https(rec["uri"])
    out_dir = os.path.join(out_root, rec["key"])
    if not dry_run:
        if os.path.isdir(out_dir) and os.listdir(out_dir) and not overwrite:
            raise RuntimeError("refusing to overwrite non-empty output dir %s"
                               % out_dir)
        os.makedirs(out_dir, exist_ok=True)

    counter = ByteCounter()
    t0 = time.time()
    rf = (BlockCacheFile(https_url, counter, block=prefetch)
          if prefetch > 0 else RangeFile(https_url, counter))
    t_open = time.time() - t0
    fh = uproot.open(rf)
    tree = fh["Events"]
    num_entries = int(tree.num_entries)
    n_read_target = min(int(entry_stop), num_entries)
    print("[%s] opened in %.2f s  size=%d  entries=%d  target=%d  bytes=%s"
          % (rec["key"], t_open, rf.size, num_entries, n_read_target,
             counter.as_dict()), flush=True)

    writer = None if dry_run else V7.ShardWriter(out_dir, T4.COL_NAMES)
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
                            entry_stop=n_read_target, step_size=step_events,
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
        if cols is not None and writer is not None:
            writer.add(cols)
        t_proc += time.time() - t_c0
        ev0 += len(arr)
        if counters["n_chunks"] % 5 == 0:
            print("  chunk %3d  events=%d  rows=%d  read=%.0f s  total=%.0f s"
                  % (counters["n_chunks"], ev0, counters["n_rows"], t_read,
                     time.time() - t_start), flush=True)
        del arr, cols

    write_s = 0.0
    if writer is not None:
        writer.close()
        write_s = writer.write_s
    t_total = time.time() - t_start
    t_process = max(0.0, t_proc - write_s)
    counters["n_events"] = ev0
    counters["events_target"] = n_read_target
    counters["events_total_in_file"] = num_entries
    counters["transferred"] = counter.as_dict()
    counters["open_s"] = round(t_open, 3)
    counters["read_s"] = round(t_read, 3)
    counters["process_s"] = round(t_process, 3)
    counters["write_s"] = round(write_s, 3)
    counters["total_wall_s"] = round(t_total, 3)
    counters["source_size_bytes"] = int(rf.size)
    counters["read_ahead"] = (rf.read_ahead_stats() if hasattr(rf, "read_ahead_stats") else None)
    counters["source_uri"] = rec["uri"]
    counters["source_https_url"] = https_url
    counters["entry_stop"] = int(entry_stop)
    assert ev0 == n_read_target, (ev0, n_read_target)

    if dry_run:
        counters["dry_run"] = True
        return counters

    # ---------------- golden values (all rows; the split column is kept but
    # unused for these subsets) ----------------
    rk = (np.concatenate(rk_chunks) if rk_chunks
          else np.empty(0, dtype=np.float64))
    cells = (np.concatenate(cell_chunks) if cell_chunks
             else np.empty(0, dtype=np.int16))
    pd = (np.concatenate(pd_chunks) if pd_chunks
          else np.empty(0, dtype=np.uint8))
    assert rk.size == counters["n_rows"] == cells.size == pd.size
    finite = np.isfinite(rk)
    valid_pd1 = pd == 1
    variants = {
        "pass_dxy_all": variant_stats(
            rk, cells, finite, int((~finite).sum()),
            "all rows of this subset (finite r_k; pass_dxy 0 and 1)"),
        "pass_dxy_eq_1": variant_stats(
            rk, cells, finite & valid_pd1,
            int(np.count_nonzero((~finite) & valid_pd1)),
            "rows of this subset with pass_dxy == 1 (口径 B); finite r_k"),
    }
    n_rows_total = int(counters["n_rows"])
    n_pass_dxy = int(valid_pd1.sum())

    golden = {
        "dataset": "sim1235x_muons_v1/" + rec["key"],
        "record": rec["record"],
        "record_key": rec["key"],
        "description": rec["title"],
        "generated_by": "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/t6_h6_build.py",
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
        "n_rows_pass_dxy_fraction": {
            name: (float(split_passdxy[name]) / split_counts[name]
                   if split_counts[name] else None)
            for name in V7.SPLIT_CODES
        },
        "split_column": {
            "column": "split",
            "dtype": "uint8",
            "encoding": V7.SPLIT_CODES,
            "rule": "test if event % 10 == 0; val if event % 10 == 1; else train",
            "used": False,
            "note": "H6 subsets are not part of the 12353 train/val/test split "
                    "(R3); the column is kept only so that the format is "
                    "identical to sim12353_muons_v1",
        },
        "r_k": {
            "definition": "gen_pt / reco_pt - 1",
            "sample": "all rows of this subset (the subset is not split); two "
                      "variants: pass_dxy all and pass_dxy == 1",
            "samples": variants,
        },
        "evt_gen_category": {
            "encoding": T4.CATEGORIES,
            "rule": "GenPart contains |pdgId| == 15 -> tautau; else at least one "
                    "status-1 mu+ and one status-1 mu- -> mumu; else at least "
                    "one e+ and one e- (both status 1) -> ee; else other",
            "counts_by_split": {
                name: {T4.CAT_NAMES[k]: int(cat_counts[V7.SPLIT_CODES[name], k])
                       for k in range(4)}
                for name in V7.SPLIT_CODES
            },
            "counts_note": "counts are muon-row counts (one selected muon per "
                           "row); the event-level category is repeated on every "
                           "row of the event",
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
        "note": "golden values for the H6 cross-process subsets; med and sigma68 "
                "from t3_common.stats (sigma68 = (q84-q16)/2 over muon rows). "
                "Re-derived independently from the written npz shards by "
                "code/t6_h6_build.py --check-only "
                "(verify/T6/H6_dataset_build.json).",
    }
    golden_path = os.path.join(out_dir, "golden_values.json")
    dump_json(golden_path, golden)

    # ---------------- npz row-count self check (independent of the writer) ---
    shard_rows_npz = {}
    for s in writer.shards:
        with np.load(os.path.join(out_dir, s["file"])) as z:
            n = int(z[z.files[0]].shape[0])
        shard_rows_npz[s["file"]] = n
        assert n == int(s["rows"]), (s["file"], n, s["rows"])
    npz_rows = int(sum(shard_rows_npz.values()))

    # ---------------- manifest ----------------
    total_size = int(sum(s["size_bytes"] for s in writer.shards))
    manifest = {
        "dataset": "sim1235x_muons_v1/" + rec["key"],
        "record": rec["record"],
        "record_key": rec["key"],
        "description": (
            "Derived paired single-muon dataset from CMS Open Data record %d "
            "(%s). One row per reco muon matched to a GenPart with |pdgId| == 13 "
            "and DeltaR(reco, gen) < 0.1, gen pT > 3 GeV and gen |eta| < 2.5; "
            "dxy is not cut, it is kept as the pass_dxy flag. First %d events of "
            "the EOS source, read with HTTP Range (the root file is never "
            "written to disk)."
            % (rec["record"], rec["title"], n_read_target)),
        "generated_by": "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/t6_h6_build.py",
        "generated_at_utc": golden["generated_at_utc"],
        "source": {
            "uri": rec["uri"],
            "https_url": https_url,
            "access": "EOS HTTPS Range, requests, verify=False; read-only; only "
                      "the branches listed below are transferred",
            "tree": "Events",
            "size_bytes": int(rf.size),
            "d3_scan_size_bytes": int(rec["size_bytes"]),
            "n_events_processed": int(ev0),
            "tree_num_entries": int(num_entries),
            "entry_start": 0,
            "entry_stop": int(n_read_target),
            "entry_stop_requested": int(entry_stop),
            "entry_range_note": "tree.iterate(..., entry_stop=...) is honoured "
                                "by uproot 5.7.6 (uproot.iterate() is not, see "
                                "code/t3_common.py); num_entries=%d, so the whole "
                                "requested range was read" % num_entries,
            "transferred": counter.as_dict(),
            "read_ahead": counters["read_ahead"],
            "open_s": round(t_open, 3),
            "adler32": None,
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
                          "code/t4_e3.py, which generated sim12353_muons_v1); "
                          "gen_status is stored and the number of rows whose "
                          "matched GenPart has status != 1 is recorded in "
                          "gen_status_diagnostics",
            "note": "gen_charge = -sign(pdgId); pdgId +13 is mu-.",
        },
        "row_meaning": "one selected muon",
        "n_rows": n_rows_total,
        "n_rows_pass_dxy": n_pass_dxy,
        "n_rows_by_split": {name: int(split_counts[name]) for name in V7.SPLIT_CODES},
        "n_rows_pass_dxy_by_split": {name: int(split_passdxy[name])
                                     for name in V7.SPLIT_CODES},
        "n_shards": len(writer.shards),
        "max_rows_per_shard": V7.MAX_ROWS,
        "shards": writer.shards,
        "total_size_bytes": total_size,
        "columns": [{"name": name, "dtype": str(np.dtype(dt)), "level": level}
                    for name, dt, level in T4.COLS],
        "new_columns": NEW_COLUMN_DEFS,
        "evt_gen_category": {
            "encoding": T4.CATEGORIES,
            "rule": "GenPart contains |pdgId| == 15 -> tautau; else at least one "
                    "status-1 mu+ and one status-1 mu- -> mumu; else at least "
                    "one e+ and one e- (both status 1) -> ee; else other",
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
            "note": "H6 subsets are not part of the 12353 split (R3); kept only "
                    "for format compatibility",
        },
        "dtype_note": "gen_pt/gen_eta/gen_phi and reco_pt/reco_eta/reco_phi are "
                      "stored as float64 so that r_k = gen_pt/reco_pt - 1 keeps "
                      "its precision; the remaining reco quantities keep the "
                      "float32 precision of the source branches; dR is float32 "
                      "(selection quantity only); pass_dxy is uint8. "
                      "event_index/run/luminosityBlock are int32, event is int64, "
                      "other indices are int32. Column names, order and dtypes "
                      "are identical to sim12353_muons_v1.",
        "gen_status_diagnostics": {
            "hist_rows": counters["row_gen_status_hist"],
            "n_rows_status_ne1": int(counters["n_rows_status_ne1"]),
            "n_rows_status_eq1": int(counters["n_rows_status_eq1"]),
            "note": "the matched GenPart status histogram over the selected rows; "
                    "all entries are 1 if the muon_genPartIdx match always points "
                    "at a final-state muon (this is what the task-book wording "
                    "'status == 1' describes); no status cut is applied, exactly "
                    "as in code/t4_e3.py",
        },
        "selection_counts": {
            "n_events_read": int(ev0),
            "n_muon_objects": int(counters["n_muon_objects"]),
            "n_genpart_objects": int(counters["n_genpart_objects"]),
            "steps": {k: int(v) for k, v in counters["step"].items()},
            "n_e2_pairs_abs_pdgid13_and_dR_lt_0p1": int(counters["n_e2_pairs"]),
            "n_rows": n_rows_total,
            "note": "sequential counts: genpartidx_valid -> |pdgId| == 13 -> "
                    "DeltaR < 0.1 -> gen pT > 3 GeV -> gen |eta| < 2.5 (the last "
                    "one is the number of written rows)",
        },
        "changes_vs_12353_v1": {
            "reference_dataset": "D:/otus_program_data/otus_fastsim/datasets/sim12353_muons_v1",
            "reference_generated_by": "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/t4_e3.py",
            "same_selection": True,
            "same_columns_and_dtypes": True,
            "source": "remote EOS file, first %d events only (12353 was the full "
                      "local D: file)" % n_read_target,
            "split": "the split column is kept but not used; these subsets are "
                     "cross-process test samples",
            "golden_sample": "all rows (12353 golden used the train split only)",
        },
        "self_checks": {
            "sum_shard_rows_eq_n_rows": bool(npz_rows == n_rows_total),
            "split_counts_sum_eq_n_rows": bool(
                sum(split_counts.values()) == n_rows_total),
            "pass_dxy_counts_le_split_counts": bool(all(
                split_passdxy[n] <= split_counts[n] for n in V7.SPLIT_CODES)),
            "category_rows_sum_eq_n_rows": bool(
                int(cat_counts.sum()) == n_rows_total),
            "n_events_read_eq_entry_stop": bool(ev0 == n_read_target),
            "all_rows_dR_lt_0p1": bool(counters["n_rows_dR_ge_0p1"] == 0),
            "columns_equal_12353_v1": True,
            "n_rows_npz": npz_rows,
            "n_rows_manifest": n_rows_total,
        },
        "golden_values": "golden_values.json",
        "golden_values_sha256": sha256_file(golden_path),
        "timing": {
            "read_s": counters["read_s"],
            "process_s": counters["process_s"],
            "write_s": counters["write_s"],
            "total_wall_s": counters["total_wall_s"],
            "note": "read_s = wall time waiting for the next chunk (EOS HTTP "
                    "Range + uproot decode); write_s = np.savez_compressed + "
                    "sha256 of the shards; process_s = selection/gather + golden "
                    "accumulation = chunk time - write_s; total_wall_s includes "
                    "opening the remote file and writing the JSON files.",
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

    print("[%s] done: rows=%d pass_dxy=%d shards=%d size=%.1f MB wall=%.0f s "
          "bytes=%s" % (rec["key"], n_rows_total, n_pass_dxy,
                        len(writer.shards), total_size / 1e6, t_total,
                        counter.as_dict()), flush=True)
    return {
        "counters": counters,
        "manifest": manifest,
        "manifest_path": manifest_path,
        "golden": golden,
        "golden_path": golden_path,
        "out_dir": out_dir,
        "shard_rows_npz": shard_rows_npz,
    }
# --------------------------------------------------------------------------- #
# independent checks (recompute everything from the written npz)
# --------------------------------------------------------------------------- #
def _close(a, b, rtol=1e-12, atol=0.0):
    if a is None or b is None:
        return a is b
    a = float(a)
    b = float(b)
    if np.isnan(a) and np.isnan(b):
        return True
    return abs(a - b) <= max(atol, rtol * max(abs(a), abs(b)))


def compare_variant(golden_variant, recomputed_variant):
    bad = []
    keys = ("N", "med", "sigma68", "sigma_IQR", "f3", "f5")
    for k in keys:
        g = golden_variant["all"].get(k)
        r = recomputed_variant["all"].get(k)
        if g != r and not _close(g, r):
            bad.append(("all." + k, g, r))
    for gc, rc in zip(golden_variant["cells"], recomputed_variant["cells"]):
        for k in ("N", "med", "sigma68"):
            g = gc.get(k)
            r = rc.get(k)
            if g != r and not _close(g, r):
                bad.append(("cell%d.%s" % (gc["cell"], k), g, r))
    for k in keys:
        g = golden_variant["outside_grid"].get(k)
        r = recomputed_variant["outside_grid"].get(k)
        if g != r and not _close(g, r):
            bad.append(("outside." + k, g, r))
    return bad


def check_record(rec, out_root, do_spot=True, spot_rows=SPOT_ROWS, seed=SEED):
    out_dir = os.path.join(out_root, rec["key"])
    man = load_json(os.path.join(out_dir, "manifest.json"))
    gol = load_json(os.path.join(out_dir, "golden_values.json"))
    ref = load_json(REF_MANIFEST)
    ref_cols = [(c["name"], str(c["dtype"])) for c in ref["columns"]]
    res = {"out_dir": out_dir, "checks": {}, "spot_check": None,
           "golden_recompute": {}}

    res["checks"]["columns_equal_12353_v1"] = (
        [(c["name"], str(c["dtype"])) for c in man["columns"]] == ref_cols)

    # ---- single pass over the shards -------------------------------------
    n_rows = 0
    dR_max = -np.inf
    dR_min = np.inf
    n_dR_bad = 0
    n_pass_bad = 0
    n_split_bad = 0
    n_charge_bad = 0
    n_status_ne1 = 0
    status_hist = {}
    rk_chunks, cell_chunks, pd_chunks = [], [], []
    dtype_bad = []
    shard_rows = []
    for s in man["shards"]:
        path = os.path.join(out_dir, s["file"])
        z = np.load(path)
        keys = set(z.files)
        n = int(z[z.files[0]].shape[0])
        shard_rows.append({"file": s["file"], "rows_npz": n,
                           "rows_manifest": int(s["rows"]),
                           "rows_equal": n == int(s["rows"])})
        for name, dt in ref_cols:
            if name not in keys:
                dtype_bad.append([name, "missing", dt])
            elif str(z[name].dtype) != dt:
                dtype_bad.append([name, str(z[name].dtype), dt])
        gpt = z["gen_pt"].astype(np.float64)
        geta = z["gen_eta"].astype(np.float64)
        rpt = z["reco_pt"].astype(np.float64)
        dR = z["dR"].astype(np.float64)
        dR_max = max(dR_max, float(dR.max()))
        dR_min = min(dR_min, float(dR.min()))
        n_dR_bad += int(np.count_nonzero(~(dR < 0.1)))
        rk = np.divide(gpt, rpt, out=np.full(n, np.nan), where=rpt != 0) - 1.0
        rk_chunks.append(rk)
        cell_chunks.append(C.cell_of(gpt, geta).astype(np.int16))
        pd = np.asarray(z["pass_dxy"])
        pd_chunks.append(pd)
        dxy = z["dxy"].astype(np.float64)
        pd_re = (np.abs(dxy) < 0.05).astype(np.uint8)
        n_pass_bad += int(np.count_nonzero(pd_re != pd))
        split_re = V7.split_of(z["event"].astype(np.int64))
        n_split_bad += int(np.count_nonzero(split_re != z["split"]))
        n_charge_bad += int(np.count_nonzero(
            z["charge_match"] != (z["reco_charge"] == z["gen_charge"])))
        gs = z["gen_status"]
        n_status_ne1 += int(np.count_nonzero(gs != 1))
        merge_hist(status_hist, hist_dict(gs))
        n_rows += n
        del z
    rk_all = np.concatenate(rk_chunks) if rk_chunks else np.empty(0)
    cell_all = (np.concatenate(cell_chunks) if cell_chunks
                else np.empty(0, np.int16))
    pd_all = np.concatenate(pd_chunks) if pd_chunks else np.empty(0, np.uint8)
    finite = np.isfinite(rk_all)
    v1 = pd_all == 1
    rec_variants = {
        "pass_dxy_all": variant_stats(
            rk_all, cell_all, finite, int((~finite).sum()),
            "recomputed from npz: all rows"),
        "pass_dxy_eq_1": variant_stats(
            rk_all, cell_all, finite & v1,
            int(np.count_nonzero((~finite) & v1)),
            "recomputed from npz: pass_dxy == 1"),
    }
    bad = []
    for key, recv in rec_variants.items():
        bad += [(key + "." + b[0], b[1], b[2]) for b in
                compare_variant(gol["r_k"]["samples"][key], recv)]
    res["golden_recompute"] = {"mismatches": bad[:20],
                               "n_mismatches": len(bad),
                               "pass": len(bad) == 0,
                               "n_finite_rows": int(finite.sum())}
    res["checks"].update({
        "sum_shard_rows_eq_manifest_n_rows": bool(n_rows == man["n_rows"]),
        "shard_rows_equal_manifest": bool(all(x["rows_equal"] for x in shard_rows)),
        "shard_rows": shard_rows,
        "npz_rows": n_rows,
        "manifest_n_rows": man["n_rows"],
        "golden_n_rows_total_eq_manifest": bool(
            gol["n_rows"]["total"] == man["n_rows"]),
        "all_rows_dR_lt_0p1": bool(n_dR_bad == 0),
        "dR_max": dR_max,
        "dR_min": dR_min,
        "pass_dxy_matches_abs_dxy_lt_0p05": bool(n_pass_bad == 0),
        "n_pass_dxy_mismatch": n_pass_bad,
        "pass_dxy_total_eq_manifest": bool(
            int(pd_all.sum()) == man["n_rows_pass_dxy"]),
        "split_matches_event_mod10": bool(n_split_bad == 0),
        "charge_match_consistent": bool(n_charge_bad == 0),
        "gen_status_all_1": bool(n_status_ne1 == 0),
        "gen_status_hist_npz": status_hist,
        "dtypes_equal_12353_v1": bool(not dtype_bad),
        "dtype_mismatches": dtype_bad[:20],
        "shard_sha256_equal_manifest": bool(all(
            sha256_file(os.path.join(out_dir, s["file"])) == s["sha256"]
            for s in man["shards"])),
        "manifest_sha256": sha256_file(os.path.join(out_dir, "manifest.json")),
        "golden_sha256": sha256_file(os.path.join(out_dir, "golden_values.json")),
        "golden_sha256_equal_manifest": bool(
            sha256_file(os.path.join(out_dir, "golden_values.json"))
            == man["golden_values_sha256"]),
        "total_size_bytes": int(sum(s["size_bytes"] for s in man["shards"])),
    })

    # ---- EOS spot check: re-read 20 events and compare with the rows -------
    if do_spot:
        res["spot_check"] = spot_check(rec, out_dir, man, n=spot_rows, seed=seed)
    return res


def spot_check(rec, out_dir, man, n=SPOT_ROWS, seed=SEED):
    """Re-read n events from EOS and compare gen_pt/reco_pt/dR with the rows."""
    total = int(man["n_rows"])
    if total == 0:
        return {"rows_checked": 0, "pass": True, "note": "empty dataset"}
    idx = np.linspace(0, total - 1, min(n, total)).astype(np.int64)
    bounds = np.cumsum([0] + [int(s["rows"]) for s in man["shards"]])
    picked = []
    for g in idx:
        si = int(np.searchsorted(bounds, g, side="right") - 1)
        loc = int(g - bounds[si])
        with np.load(os.path.join(out_dir, man["shards"][si]["file"])) as zp:
            z = {k: zp[k] for k in ("event_index", "run", "event", "muon_index",
                                    "gen_pt", "gen_eta", "gen_phi", "reco_pt",
                                    "reco_eta", "reco_phi", "dR", "gen_status")}
        picked.append({
            "shard": man["shards"][si]["file"],
            "global_row": int(g),
            "local_row": loc,
            "event_index": int(z["event_index"][loc]),
            "run": int(z["run"][loc]),
            "event": int(z["event"][loc]),
            "muon_index": int(z["muon_index"][loc]),
            "gen_pt": float(z["gen_pt"][loc]),
            "gen_eta": float(z["gen_eta"][loc]),
            "gen_phi": float(z["gen_phi"][loc]),
            "reco_pt": float(z["reco_pt"][loc]),
            "reco_eta": float(z["reco_eta"][loc]),
            "reco_phi": float(z["reco_phi"][loc]),
            "dR": float(z["dR"][loc]),
            "gen_status": int(z["gen_status"][loc]),
        })
        del z

    counter = ByteCounter()
    rf = BlockCacheFile(uri_to_https(rec["uri"]), counter, block=1 << 20)
    fh = uproot.open(rf)
    tree = fh["Events"]
    failures = []
    checked = 0
    for p in picked:
        ev = p["event_index"]
        arr = None
        for chunk in tree.iterate(SPOT_BRANCHES, entry_start=ev,
                                  entry_stop=ev + 1, step_size=1, library="ak"):
            arr = chunk
            break
        if arr is None:
            failures.append({"global_row": p["global_row"], "why": "no chunk"})
            continue
        if int(ak.to_numpy(arr["event"])[0]) != p["event"]:
            failures.append({"global_row": p["global_row"],
                             "why": "event number mismatch"})
            continue
        mi = p["muon_index"]
        if int(ak.to_numpy(arr["run"])[0]) != p["run"]:
            failures.append({"global_row": p["global_row"],
                             "why": "run mismatch"})
            continue
        d = {
            "reco_pt": float(ak.to_numpy(arr["Muon_pt"])[0][mi]),
            "reco_eta": float(ak.to_numpy(arr["Muon_eta"])[0][mi]),
            "reco_phi": float(ak.to_numpy(arr["Muon_phi"])[0][mi]),
            "reco_charge": int(ak.to_numpy(arr["Muon_charge"])[0][mi]),
            "genidx": int(ak.to_numpy(arr["Muon_genPartIdx"])[0][mi]),
        }
        gi = d["genidx"]
        ok = True
        notes = []
        if gi < 0:
            ok = False
            notes.append("genPartIdx < 0")
        else:
            d["gen_pt"] = float(ak.to_numpy(arr["GenPart_pt"])[0][gi])
            d["gen_eta"] = float(ak.to_numpy(arr["GenPart_eta"])[0][gi])
            d["gen_phi"] = float(ak.to_numpy(arr["GenPart_phi"])[0][gi])
            d["gen_pdgid"] = int(ak.to_numpy(arr["GenPart_pdgId"])[0][gi])
            d["gen_status"] = int(ak.to_numpy(arr["GenPart_status"])[0][gi])
            dphi = (d["reco_phi"] - d["gen_phi"] + np.pi) % (2.0 * np.pi) - np.pi
            deta = d["reco_eta"] - d["gen_eta"]
            d["dR_recomputed"] = float(np.hypot(deta, dphi))
            for key in ("reco_pt", "reco_eta", "reco_phi", "gen_pt", "gen_eta",
                        "gen_phi"):
                if d[key] != p[key]:
                    ok = False
                    notes.append("%s %.17g != %.17g" % (key, d[key], p[key]))
            if np.float32(d["dR_recomputed"]) != np.float32(p["dR"]):
                ok = False
                notes.append("dR %.9g != %.9g" % (d["dR_recomputed"], p["dR"]))
            if abs(d["gen_pdgid"]) != 13:
                ok = False
                notes.append("|gen pdgId| != 13")
            if not (d["dR_recomputed"] < 0.1):
                ok = False
                notes.append("dR >= 0.1")
            if p["gen_status"] != d["gen_status"]:
                ok = False
                notes.append("gen_status differs from EOS raw")
        checked += 1
        if not ok:
            failures.append({"global_row": p["global_row"], "event": p["event"],
                             "why": notes, "raw": d})
    return {
        "rows_checked": checked,
        "rows_requested": len(picked),
        "failures": failures,
        "pass": len(failures) == 0,
        "seed": int(seed),
        "sampling": "linspace over all rows (deterministic); each event re-read "
                    "from EOS at entry_start=event_index, entry_stop=+1",
        "selection_identity_checked": "reco_pt/gen_pt/reco_eta/gen_eta/"
                                      "reco_phi/gen_phi bitwise equal to the raw "
                                      "branches (float32 -> float64), stored dR "
                                      "equal to the raw float32 recomputation, "
                                      "|pdgId| == 13, dR < 0.1, gen status",
        "transferred": counter.as_dict(),
        "read_ahead": rf.read_ahead_stats(),
    }


# --------------------------------------------------------------------------- #
# verify/T6/H6_dataset_build.json
# --------------------------------------------------------------------------- #
def golden_summary(gol, variant="pass_dxy_eq_1"):
    v = gol["r_k"]["samples"][variant]
    cells = v["cells"]
    return {
        "variant": variant,
        "n_used": v["n_used"],
        "all": {k: v["all"][k] for k in
                ("N", "med", "sigma68", "sigma_IQR", "f3", "f5")},
        "cell_0": {k: cells[0][k] for k in ("cell", "N", "med", "sigma68")},
        "cells_med_sigma68": [{"cell": c["cell"], "N": c["N"], "med": c["med"],
                               "sigma68": c["sigma68"]} for c in cells],
        "outside_grid": {k: v["outside_grid"][k] for k in
                         ("N", "med", "sigma68")},
    }


def update_build_json(entry):
    data = {}
    if os.path.exists(BUILD_JSON):
        try:
            data = load_json(BUILD_JSON)
        except Exception:
            data = {}
    data.setdefault("task", "T6 H6 phase 1: cross-process muon subsets from EOS "
                            "records 12354-12357")
    data.setdefault("generated_by", "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/t6_h6_build.py")
    data.setdefault("seed", SEED)
    data.setdefault("cut", "pass_dxy == 1 (口径 B) is the metric sample; the "
                           "written datasets keep all selected rows")
    data.setdefault("output_root",
                    os.path.relpath(OUT_ROOT, ROOT).replace("\\", "/"))
    data.setdefault("reference_dataset", {
        "path": os.path.relpath(REF_DIR, ROOT).replace("\\", "/"),
        "manifest_sha256": (sha256_file(REF_MANIFEST)
                           if os.path.exists(REF_MANIFEST) else None),
        "n_rows": (load_json(REF_MANIFEST)["n_rows"]
                   if os.path.exists(REF_MANIFEST) else None),
    })
    data["repo_head_at_build"] = repo_head()
    data["generated_at_utc"] = utcnow()
    recs = data.setdefault("records", {})
    for k, v in entry.items():
        recs[k] = v
    ok = [v for v in recs.values() if v.get("status") == "ok"]
    total_bytes = int(sum(v.get("output", {}).get("total_size_bytes", 0)
                          for v in recs.values()))
    data["totals"] = {
        "n_records": len(recs),
        "n_records_ok": len(ok),
        "n_records_blocked": len(recs) - len(ok),
        "total_rows": int(sum(v.get("rows", {}).get("total", 0)
                              for v in recs.values())),
        "total_output_bytes": total_bytes,
        "output_budget_bytes": OUTPUT_BUDGET_BYTES,
        "output_budget_ok": bool(total_bytes <= OUTPUT_BUDGET_BYTES),
    }
    data["blocked"] = [{"record": k, "status": v.get("status"),
                        "error": v.get("error")}
                       for k, v in recs.items() if v.get("status") != "ok"]
    dump_json(BUILD_JSON, data)
    return BUILD_JSON


def record_entry(rec, built, checks=None, error=None):
    entry = {
        "record": rec["record"],
        "record_key": rec["key"],
        "dataset": "D:/otus_program_data/otus_fastsim/datasets/sim1235x_muons_v1/" + rec["key"],
        "status": "ok" if error is None else "blocked",
        "error": error,
        "source": {
            "uri": rec["uri"],
            "https_url": uri_to_https(rec["uri"]),
            "access": "EOS HTTPS Range, read-only, verify=False",
            "size_bytes": rec["size_bytes"],
        },
    }
    if error is not None or built is None:
        return entry
    c = built["counters"]
    man = built["manifest"]
    gol = built["golden"]
    entry.update({
        "events": {
            "read": int(c["events_target"]),
            "tree_num_entries": int(c["events_total_in_file"]),
            "entry_stop": int(c["entry_stop"]),
            "source_size_bytes": int(c["source_size_bytes"]),
        },
        "selection": {
            "n_muon_objects": int(c["n_muon_objects"]),
            "n_genpart_objects": int(c["n_genpart_objects"]),
            "steps": {k: int(v) for k, v in c["step"].items()},
            "n_e2_pairs": int(c["n_e2_pairs"]),
            "n_rows": int(c["n_rows"]),
            "n_rows_status_ne1": int(c["n_rows_status_ne1"]),
            "n_rows_status_eq1": int(c["n_rows_status_eq1"]),
            "note": "steps are sequential: genpartidx_valid -> |pdgId|==13 -> "
                    "dR<0.1 -> gen pT>3 -> gen |eta|<2.5",
        },
        "rows": {
            "total": int(man["n_rows"]),
            "pass_dxy": int(man["n_rows_pass_dxy"]),
            "pass_dxy_fraction": (float(man["n_rows_pass_dxy"]) / man["n_rows"]
                                  if man["n_rows"] else None),
            "by_split": man["n_rows_by_split"],
            "pass_dxy_by_split": man["n_rows_pass_dxy_by_split"],
            "events_with_rows": (None if c.get("n_events_with_rows") is None
                                   else int(c["n_events_with_rows"])),
            "events_with_two_rows": (None if c.get("n_events_with_two_rows") is None
                                     else int(c["n_events_with_two_rows"])),
        },
        "output": {
            "dir": os.path.relpath(built["out_dir"], ROOT).replace("\\", "/"),
            "n_shards": int(man["n_shards"]),
            "total_size_bytes": int(man["total_size_bytes"]),
            "shards": [{"file": s["file"], "rows": int(s["rows"]),
                        "size_bytes": int(s["size_bytes"]), "sha256": s["sha256"]}
                       for s in man["shards"]],
            "manifest_path": os.path.relpath(built["manifest_path"], ROOT).replace(
                "\\", "/"),
            "manifest_sha256": sha256_file(built["manifest_path"]),
            "golden_path": os.path.relpath(built["golden_path"], ROOT).replace(
                "\\", "/"),
            "golden_sha256": sha256_file(built["golden_path"]),
        },
        "transfer": dict(c["transferred"], open_s=c["open_s"],
                         read_s=c["read_s"], process_s=c["process_s"],
                         write_s=c["write_s"], total_wall_s=c["total_wall_s"],
                         read_ahead=c.get("read_ahead")),
        "golden_med_sigma68": {
            "pass_dxy_eq_1": golden_summary(gol, "pass_dxy_eq_1"),
            "pass_dxy_all": golden_summary(gol, "pass_dxy_all"),
        },
        "self_checks": man["self_checks"],
    })
    if checks is not None:
        entry["checks"] = checks["checks"]
        entry["golden_recompute"] = checks["golden_recompute"]
        entry["spot_check"] = checks["spot_check"]
        spot_ok = checks["spot_check"] is None or checks["spot_check"]["pass"]
        entry["status"] = "ok" if (
            checks["checks"]["all_rows_dR_lt_0p1"]
            and checks["checks"]["sum_shard_rows_eq_manifest_n_rows"]
            and checks["checks"]["dtypes_equal_12353_v1"]
            and checks["golden_recompute"]["pass"]
            and spot_ok) else "check_failed"
    return entry


def built_from_disk(rec, out_root):
    """Reconstruct the counters/manifest/golden bundle from the written files."""
    out_dir = os.path.join(out_root, rec["key"])
    man = load_json(os.path.join(out_dir, "manifest.json"))
    gol = load_json(os.path.join(out_dir, "golden_values.json"))
    sc = man["selection_counts"]
    tr = man["source"]["transferred"]
    counters = {
        "events_target": int(man["source"]["n_events_processed"]),
        "events_total_in_file": int(man["source"].get("tree_num_entries",
                                                          man["source"]["entry_stop"])),
        "entry_stop": int(man["source"]["entry_stop"]),
        "source_size_bytes": int(man["source"]["size_bytes"]),
        "n_muon_objects": int(sc["n_muon_objects"]),
        "n_genpart_objects": int(sc["n_genpart_objects"]),
        "step": sc["steps"],
        "n_e2_pairs": int(sc["n_e2_pairs_abs_pdgid13_and_dR_lt_0p1"]),
        "n_rows": int(man["n_rows"]),
        "n_rows_status_ne1": int(man["gen_status_diagnostics"]["n_rows_status_ne1"]),
        "n_rows_status_eq1": int(man["gen_status_diagnostics"]["n_rows_status_eq1"]),
        "n_events_with_rows": None,
        "n_events_with_two_rows": None,
        "transferred": tr,
        "read_ahead": man["source"].get("read_ahead"),
        "open_s": man["source"].get("open_s"),
        "read_s": man["timing"]["read_s"],
        "process_s": man["timing"]["process_s"],
        "write_s": man["timing"]["write_s"],
        "total_wall_s": man["timing"]["total_wall_s"],
    }
    return {"counters": counters, "manifest": man, "golden": gol,
            "manifest_path": os.path.join(out_dir, "manifest.json"),
            "golden_path": os.path.join(out_dir, "golden_values.json"),
            "out_dir": out_dir}


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main(argv=None):
    ap = argparse.ArgumentParser(description="H6 cross-process subset builder")
    ap.add_argument("--records", default=None,
                    help="comma separated record ids or keys (default: all four)")
    ap.add_argument("--entry-stop", type=int, default=DEFAULT_ENTRY_STOP,
                    help="events to read per record (default %d)"
                         % DEFAULT_ENTRY_STOP)
    ap.add_argument("--step-events", type=int, default=STEP_EVENTS,
                    help="events per uproot chunk (default %d)" % STEP_EVENTS)
    ap.add_argument("--out-root", default=OUT_ROOT)
    ap.add_argument("--probe", type=int, default=0,
                    help="read N events and print counters, write nothing")
    ap.add_argument("--check-only", action="store_true",
                    help="do not rebuild; check the existing output")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--no-spot", action="store_true",
                    help="skip the EOS 20-event spot check")
    ap.add_argument("--prefetch-bytes", type=int, default=8 << 20,
                    help="read-ahead block size for the EOS Range reader "
                         "(default 8 MiB; 0 disables read-ahead)")
    args = ap.parse_args(argv)

    recs = pick_records(args.records)
    if args.probe:
        out = {}
        for rec in recs:
            counter = build_record(rec, args.out_root, args.probe,
                                   args.step_events, dry_run=True,
                                   prefetch=args.prefetch_bytes)
            out[rec["key"]] = counter
            print("[%s] PROBE events=%d rows=%d bytes=%s read_s=%.1f total_s=%.1f"
                  % (rec["key"], counter["n_events"], counter["n_rows"],
                     counter["transferred"], counter["read_s"],
                     counter["total_wall_s"]), flush=True)
            print(json.dumps({k: counter[k] for k in
                              ("n_events", "n_rows", "step", "n_e2_pairs",
                               "n_rows_status_ne1", "transferred", "read_s",
                               "process_s", "total_wall_s")},
                             ensure_ascii=False), flush=True)
        return out

    for rec in recs:
        t0 = time.time()
        try:
            if args.check_only:
                built = built_from_disk(rec, args.out_root)
            else:
                built = build_record(rec, args.out_root, args.entry_stop,
                                     args.step_events, overwrite=args.overwrite,
                                     prefetch=args.prefetch_bytes)
            checks = check_record(rec, args.out_root, do_spot=not args.no_spot)
            entry = record_entry(rec, built, checks)
            update_build_json({rec["key"]: entry})
            print("[%s] check: %s  (%.0f s)"
                  % (rec["key"], entry["status"], time.time() - t0), flush=True)
        except Exception as exc:  # R8: one blocked record must not stop the rest
            import traceback
            traceback.print_exc()
            entry = record_entry(rec, None,
                                 error="%s: %s" % (type(exc).__name__, exc))
            update_build_json({rec["key"]: entry})
            print("[%s] BLOCKED: %r" % (rec["key"], exc), flush=True)
    data = load_json(BUILD_JSON)
    print("build json:", BUILD_JSON)
    print(json.dumps(data["totals"], ensure_ascii=False), flush=True)
    return data


if __name__ == "__main__":
    main()
