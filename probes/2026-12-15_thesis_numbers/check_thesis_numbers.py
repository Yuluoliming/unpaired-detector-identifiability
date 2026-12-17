# -*- coding: utf-8 -*-
"""Check of the numbers printed in paper/thesis/thesis_draft.tex (Draft 1.1) against stored artifacts.

Run from this folder:  ../../.venv/Scripts/python.exe check_thesis_numbers.py
Writes check_thesis_numbers.json and uncovered_numbers.tsv. Reads only.

The raw value is rounded once to the printed decimals. As a test of the test, the raw value of every entry is also
shifted by one unit of the last printed digit; the comparison has to fail then ("shifted_values_not_caught" counts misses).
"""
import datetime
import hashlib
import importlib
import json
from pathlib import Path

import numcheck as N

FILES = ("e1_diagnosis", "e2_boundary", "e3_kernel", "e4_fit", "e5_data", "e6_rest", "e7_repeats")
for m in FILES:
    importlib.import_module(m)

NOTE_ONLY = [e for e in N.ENTRIES if "note only" in e["source"] or "STATUS.md" in e["source"] or "NOTE.md" in e["source"]]
bad = [e for e in N.ENTRIES if not e["ok"]]
miss = [e for e in N.ENTRIES if e["shifted_caught"] is False]
un = N.uncovered()
files = sorted({s.strip(" ,;()") for e in N.ENTRIES for s in e["source"].replace(",", " ").split() if "/" in s and s.strip(" ,;()").endswith((".json", ".npz", ".csv"))})
sha = {f: hashlib.sha256((N.ROOT / f).read_bytes()).hexdigest() for f in files if (N.ROOT / f).is_file()}
out = {"label": "numbers printed in the thesis (Draft 1.1) against stored artifacts, rounded once from the raw value",
       "date": datetime.date.today().isoformat(),
       "thesis": "paper/thesis/thesis_draft.tex", "thesis_sha256_lf": hashlib.sha256(N.RAW.encode("utf-8")).hexdigest(),
       "entries": len(N.ENTRIES), "not_ok": bad, "shifted_values_not_caught": len(miss),
       "entries_whose_source_is_a_note": [{k: e[k] for k in ("line", "printed", "source")} for e in NOTE_ONLY],
       "numbers_no_entry_covers": len(un), "source_files": sha,
       "rows": [{k: e[k] for k in ("line", "printed", "value", "source", "mode", "ok")} for e in sorted(N.ENTRIES, key=lambda e: (e["line"] or 0))]}
here = Path(__file__).resolve().parent
(here / "check_thesis_numbers.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8", newline="\n")
L = N.RAW.split("\n")
(here / "uncovered_numbers.tsv").write_text("line\tnumber\ttext\n" + "\n".join("%d\t%s\t%s" % (l, t, L[l - 1].strip()) for l, t, _ in un) + "\n", encoding="utf-8", newline="\n")
print("entries %d, not ok %d, shifted values not caught %d, from a note %d, source files %d, numbers without an entry %d"
      % (len(N.ENTRIES), len(bad), len(miss), len(NOTE_ONLY), len(sha), len(un)))
for e in bad:
    print("  ", e.get("line"), e["printed"], e["value"], e["source"][:110], e.get("problem", ""))
