# -*- coding: utf-8 -*-
import csv, json, re, sys
from pathlib import Path
import yaml

ROOT = Path.cwd()
raw = (ROOT/"paper"/"main.tex").read_text(encoding="utf-8")
spec = json.loads((ROOT/"tmp"/"n4_spec.json").read_text(encoding="utf-8"))
pos = json.loads((ROOT/"docs"/"paper_numbers"/"occurrences_pos.json").read_text(encoding="utf-8"))
rows = {r["occ_id"]: r for r in csv.DictReader((ROOT/"docs"/"paper_numbers"/"occurrences.csv").open(encoding="utf-8", newline=""))}

def collapse(s):
    return re.sub(r"\s+", " ", s).strip()

collapsed = collapse(raw)

occs = []
problems = []
for oid, qid, mode in spec["occ"]:
    r = rows[oid]
    text = r["text"]
    p = int(pos[oid])
    if raw[p:p+len(text)] != text:
        problems.append((oid, "raw mismatch", repr(raw[p:p+len(text)]), repr(text)))
        continue
    anchor = None
    for pad in (55, 80, 120, 180, 260, 380, 520):
        start = max(0, p - pad)
        while start > 0 and raw[start].isspace():
            start -= 1
        end = min(len(raw), p + len(text) + pad)
        while end < len(raw) and not raw[end-1].isspace():
            end += 1
        a = collapse(raw[start:end])
        cidx = len(re.sub(r"\s+", " ", raw[:p]))
        s0 = collapsed.find(a)
        if s0 < 0:
            continue
        idx = cidx - s0
        if idx < 0 or a[idx:idx+len(text)] != text:
            continue
        if collapsed.count(a) == 1:
            anchor = a
            nth = a[:idx].count(text) + 1
            break
    if not anchor:
        problems.append((oid, "no unique anchor", "", text))
        continue
    occs.append({
        "quantity": qid,
        "anchor": anchor,
        "text": text,
        "nth": nth,
        "round": mode or "auto",
        "section": r["section"],
    })

if problems:
    print("PROBLEMS", len(problems))
    for x in problems[:20]:
        print(x)
    sys.exit(1)

out = {
    "meta": {
        "task": "PAPER_NUMBER_MAP N4 abstract and introduction",
        "paper": "C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex",
        "note": "anchors are literal substrings after whitespace collapse; nth disambiguates repeated tokens inside an anchor",
    },
    "quantities": spec["quantities"],
    "occurrences": occs,
}
(ROOT/"docs"/"paper_numbers"/"number_map.yaml").write_text(yaml.safe_dump(out, allow_unicode=True, sort_keys=False, width=200), encoding="utf-8")
print("WROTE", len(occs), "occurrences", len(spec["quantities"]), "quantities")
for o in occs[:3]:
    print(o["quantity"], "|", o["anchor"][:80], "|", o["text"], o["nth"])