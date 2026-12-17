import pathlib, ast
# 1) shape_objective: honour ANCHOR_SUFFIX
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/shape_objective.py")
raw = p.read_bytes(); bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")
old = 'SUMMARY = ROOT / "results" / "anchoring" / "summary.json"'
new = ('_SUFFIX = __import__("os").environ.get("ANCHOR_SUFFIX", "")\n'
       'SUMMARY = ROOT / "results" / "anchoring" / f"summary{_SUFFIX}.json"')
assert old in s
s = s.replace(old, new, 1)
p.write_text(s, encoding="utf-8-sig" if bom else "utf-8", newline="\n")
ast.parse(s); print("shape_objective: ANCHOR_SUFFIX wired")

# 2) fit_anchors_v2: same suffix for the histogram file
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/fit_anchors_v2.py")
raw = p.read_bytes(); bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")
old = 'HISTS = ROOT / "work" / "hists" / "anchor_mass_hists.npz"'
new = ('_SUFFIX = __import__("os").environ.get("ANCHOR_SUFFIX", "")\n'
       'HISTS = ROOT / "work" / "hists" / f"anchor_mass_hists{_SUFFIX}.npz"')
assert old in s
s = s.replace(old, new, 1)
p.write_text(s, encoding="utf-8-sig" if bom else "utf-8", newline="\n")
ast.parse(s); print("fit_anchors_v2: ANCHOR_SUFFIX wired")

# 3) validate_hist: filter the loaded events by the same event-level split
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/validate_hist.py")
raw = p.read_bytes(); bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")
old = """    ap.add_argument("--kin-cap", type=int, default=KIN_LOAD_CAP,"""
new = """    ap.add_argument("--split", choices=("all", "train", "test"), default="all",
                    help="event-level split; the same predicate as measure_anchor --split")
    ap.add_argument("--kin-cap", type=int, default=KIN_LOAD_CAP,"""
assert old in s
s = s.replace(old, new, 1)
old2 = """            for k in arr:
                sel = (arr["m"] >= m_lo) & (arr["m"] <= m_hi)"""
new2 = """            eid = arr["event_id"]
            keep_split = np.ones(eid.shape[0], dtype=bool)
            if split != "all":
                keep_split = (((eid % 2) == 0) == (split == "train"))
            for k in arr:
                sel = (arr["m"] >= m_lo) & (arr["m"] <= m_hi) & keep_split"""
assert old2 in s, "load loop pattern not found"
s = s.replace(old2, new2, 1)
p.write_text(s, encoding="utf-8-sig" if bom else "utf-8", newline="\n")
ast.parse(s); print("validate_hist: --split added")
for i,l in enumerate(s.splitlines(),1):
    if "keep_split" in l or "split" in l and "add_argument" in l: print(f"  {i}: {l.strip()}")
