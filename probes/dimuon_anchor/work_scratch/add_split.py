import pathlib, ast
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/measure_anchor.py")
raw = p.read_bytes(); bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")
old = """def main() -> int:
    use_nmu = "--nmuon2" in sys.argv"""
new = '''def main() -> int:
    use_nmu = "--nmuon2" in sys.argv
    # EVENT-LEVEL SPLIT: assign whole events to train/test by a stable hash of the
    # event id, so no event can contribute pairs to both halves. This is what an
    # independent test requires when one event yields several dimuon pairs.
    split = "all"
    for a in sys.argv[1:]:
        if a.startswith("--split="):
            split = a.split("=", 1)[1]
    assert split in ("all", "train", "test"), split
    outdir = OUT
    if split != "all":
        outdir = OUT.parent / f"{OUT.name}_{split}"'''
assert old in s
s = s.replace(old, new, 1)
# apply the split mask right after the nMuon selection
old2 = """        if use_nmu:
            keep0 = nmu == 2
            m = m[keep0]
            pt1, pt2, e1, e2 = pt1[keep0], pt2[keep0], e1[keep0], e2[keep0]"""
new2 = """        if use_nmu:
            keep0 = nmu == 2
            m = m[keep0]
            pt1, pt2, e1, e2 = pt1[keep0], pt2[keep0], e1[keep0], e2[keep0]
        if split != "all":
            eid = z["event_id"]
            if use_nmu:
                eid = eid[keep0]
            want_train = split == "train"
            keep_s = ((eid % 2) == 0) == want_train
            m = m[keep_s]
            pt1, pt2, e1, e2 = (pt1[keep_s], pt2[keep_s], e1[keep_s], e2[keep_s])"""
assert old2 in s
s = s.replace(old2, new2, 1)
p.write_text(s, encoding="utf-8-sig" if bom else "utf-8", newline="\n")
ast.parse(s)
print("event-level split added (--split=all|train|test)")
# check how the output dir is used later
for i,l in enumerate(s.splitlines(),1):
    if "OUT" in l and ("/" in l or "write" in l or "json" in l): print(f"  {i}: {l.strip()}")
