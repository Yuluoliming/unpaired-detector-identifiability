# -*- coding: utf-8 -*-
import csv, json, re, sys
from pathlib import Path
import yaml

ROOT = Path.cwd()
raw = (ROOT/"paper"/"main.tex").read_text(encoding="utf-8")
yam = ROOT/"docs"/"paper_numbers"/"number_map.yaml"
spec = yaml.safe_load(yam.read_text(encoding="utf-8"))
pos = json.loads((ROOT/"docs"/"paper_numbers"/"occurrences_pos.json").read_text(encoding="utf-8"))
rows = {r["occ_id"]: r for r in csv.DictReader((ROOT/"docs"/"paper_numbers"/"occurrences.csv").open(encoding="utf-8", newline=""))}
map_ = json.loads((ROOT/"tmp"/"n5_map.json").read_text(encoding="utf-8"))
qadd = {}
for f in ("n5_q1.json","n5_q2.json","n5_q3.json"):
    qadd.update(json.loads((ROOT/"tmp"/f).read_text(encoding="utf-8")))

def collapse(s):
    return re.sub(r"\s+", " ", s).strip()

collapsed = collapse(raw)
occs = []
problems = []
for oid, pair in map_.items():
    qid, mode = pair[0], (pair[1] if len(pair) > 1 else "auto")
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
    occs.append({"quantity": qid, "anchor": anchor, "text": text, "nth": nth, "round": mode, "section": r["section"]})

if problems:
    print("PROBLEMS", len(problems))
    for x in problems[:30]:
        print(x)
    sys.exit(1)

existing_q = spec.get("quantities", {})
added = 0
for qid, d in qadd.items():
    if qid in existing_q:
        continue
    existing_q[qid] = d
    added += 1
old_occ = [o for o in spec.get("occurrences", []) if o.get("section") in ("Abstract", "Introduction")]
spec["quantities"] = existing_q
spec["occurrences"] = old_occ + occs
spec["meta"]["task"] = "PAPER_NUMBER_MAP N4 abstract+introduction; N5 data anchors response model"
yam.write_text(yaml.safe_dump(spec, allow_unicode=True, sort_keys=False, width=200), encoding="utf-8")
print("WROTE", len(spec["occurrences"]), "occurrences", len(existing_q), "quantities; added", added, "N5 quantities", len(occs), "N5 occurrences")
