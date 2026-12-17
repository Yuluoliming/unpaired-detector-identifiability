# -*- coding: utf-8 -*-
"""T6 H6 feasibility probe: EOS HTTPS range throughput on record 12354 (TTbar)."""
import sys, time
sys.path.insert(0, r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim\code")
import numpy as np
from eos_remote import ByteCounter, RangeFile, uri_to_https
import uproot

URI = "root://eospublic.cern.ch//eos/opendata/cms/derived-data/AOD2NanoAODOutreachTool/TTbar.root"
cnt = ByteCounter()
t0 = time.time()
rf = RangeFile(uri_to_https(URI), cnt)
print("size", rf.size, "open %.2fs" % (time.time() - t0), cnt.as_dict(), flush=True)
t0 = time.time()
blob = rf.read(8 * 1024 * 1024)
dt = time.time() - t0
print("read 8MB %.2fs -> %.2f MB/s" % (dt, 8.0 / dt), cnt.as_dict(), flush=True)

t1 = time.time()
f = uproot.open(rf)
tree = f["Events"]
print("open tree %.2fs n_entries=%d branches=%d" % (time.time() - t1, tree.num_entries, len(tree.keys())), flush=True)

for label, exprs, stop in [
    ("muon_pt_200k", ["Muon_pt"], 200_000),
    ("genpart_200k", ["GenPart_pdgId", "GenPart_status"], 200_000),
]:
    c = ByteCounter()
    rf2 = RangeFile(uri_to_https(URI), c)
    f2 = uproot.open(rf2)
    tr = f2["Events"]
    t2 = time.time()
    n = 0
    for ch in tr.iterate(exprs, entry_start=0, entry_stop=stop, step_size=100_000, library="ak"):
        n += len(ch[exprs[0]])
    dt = time.time() - t2
    print("%-16s %.1fs  %.2f MB  %.2f MB/s  rows=%d" % (label, dt, c.as_dict()["mb"], c.as_dict()["mb"] / dt, n), flush=True)
