"""Map the physical byte ranges uproot reads on the remote H6 probe.

Read-only diagnostic (R1).  Wraps code/eos_remote.RangeFile with a logger,
iterates the first N events of record 12354 exactly as code/t6_h6_build.py
does, then simulates aligned-block caches (block sizes 128 KiB .. 8 MiB, LRU
keep 3/8/64) from the recorded (pos, n) sequence to choose the reader
strategy for the real build.

Writes verify/T6/H6_rangemap.json.
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import uproot  # noqa: E402

import t3_common as C  # noqa: E402
import t3_v7 as V7  # noqa: E402
import t4_e3 as T4  # noqa: E402
from eos_remote import ByteCounter, RangeFile, uri_to_https  # noqa: E402

RECORD = 12354
URI = ("root://eospublic.cern.ch//eos/opendata/cms/derived-data/"
       "AOD2NanoAODOutreachTool/TTbar.root")
OUT = os.path.join(C.ROOT_DIR, "verify", "T6", "H6_rangemap.json")
N_EVENTS = int(sys.argv[1]) if len(sys.argv) > 1 else 200000


class LoggingFile(RangeFile):
    def __init__(self, url, counter=None, chunk=8 << 20):
        super().__init__(url, counter=counter, chunk=chunk)
        self.reads = []

    def read(self, n):
        pos = self.pos
        data = super().read(n)
        if len(data) > 0:
            self.reads.append((int(pos), int(len(data))))
        return data


def simulate(reads, block, keep, size):
    """Aligned-block cache simulation: returns fetch count / bytes / hit bytes."""
    loaded = []          # LRU-ish list, most recent last
    fetched = 0
    served = 0
    hit_bytes = 0
    miss_bytes = 0
    for pos, n in reads:
        while n > 0:
            b = (pos // block) * block
            off = pos - b
            take = min(block - off, n)
            if b in loaded:
                cached = loaded.pop(loaded.index(b))
                loaded.append(cached)
                hit_bytes += take
            else:
                fetched += 1
                miss_bytes += max(0, min(block, size - b))
                loaded.append(b)
                if len(loaded) > keep:
                    loaded.pop(0)
            served += take
            pos += take
            n -= take
    return {"block_bytes": block, "keep": keep, "fetches": fetched,
            "fetch_bytes": miss_bytes, "hit_bytes": hit_bytes,
            "served_bytes": served}


def merge_reads(reads):
    out = []
    for pos, n in reads:
        if out and pos == out[-1][0] + out[-1][1]:
            out[-1][1] += n
        else:
            out.append([pos, n])
    return out


def main():
    counter = ByteCounter()
    t0 = time.time()
    lf = LoggingFile(uri_to_https(URI), counter=counter)
    t_open0 = time.time()
    fh = uproot.open(lf)
    tree = fh["Events"]
    n_open_reads = len(lf.reads)
    t_open = time.time() - t_open0
    n_read = min(N_EVENTS, int(tree.num_entries))
    t_iter0 = time.time()
    ev = 0
    for arr in tree.iterate(list(V7.BRANCHES), entry_start=0,
                            entry_stop=n_read, step_size=1_000_000,
                            library="ak"):
        ev += len(arr)
        del arr
    t_iter = time.time() - t_iter0
    t_total = time.time() - t0
    reads = lf.reads[n_open_reads:]
    size = int(lf.size)
    merged = merge_reads(reads)
    span_min = min(p for p, _ in merged)
    span_max = max(p + n for p, n in merged)
    sims = []
    for block in (1 << 17, 1 << 18, 1 << 19, 1 << 20, 2 << 20, 4 << 20, 8 << 20):
        for keep in (3, 8, 64):
            sims.append(simulate(merged, block, keep, size))
    out = {
        "record": RECORD,
        "source": "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/t6_h6_rangemap.py",
        "uri": URI,
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_events": ev,
        "n_open_reads": n_open_reads,
        "open_s": round(t_open, 3),
        "iterate_s": round(t_iter, 3),
        "total_wall_s": round(t_total, 3),
        "n_reads": len(reads),
        "n_merged": len(merged),
        "served_bytes": int(sum(n for _, n in reads)),
        "span_bytes": int(span_max - span_min),
        "span_start": int(span_min),
        "span_end": int(span_max),
        "file_size_bytes": size,
        "counter": counter.as_dict(),
        "merged_head": merged[:40],
        "sims": sims,
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: out[k] for k in
                      ("n_events", "n_reads", "n_merged", "served_bytes",
                       "span_bytes", "counter", "open_s", "iterate_s",
                       "total_wall_s")}, indent=1))
    for s in sims:
        print("block=%7.1f KiB keep=%2d fetches=%4d fetch=%7.1f MB waste=%5.1fx"
              % (s["block_bytes"] / 1024, s["keep"], s["fetches"],
                 s["fetch_bytes"] / 1e6,
                 s["fetch_bytes"] / max(1, s["served_bytes"])))


if __name__ == "__main__":
    main()
