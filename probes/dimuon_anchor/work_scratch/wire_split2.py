import pathlib, ast
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/validate_hist.py")
raw = p.read_bytes(); bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")

# 1. the loader takes a split argument
old = '''def load_kinematics(m_lo, m_hi, cap=KIN_LOAD_CAP):
    keys = ("pt1", "eta1", "phi1", "q1", "pt2", "eta2", "phi2", "q2")
    acc = {k: [] for k in keys}
    tot = 0
    for sh in sorted(DSET.glob("part-*.npz")):
        with np.load(sh) as z:
            m = z["m"]
            sel = (m >= m_lo) & (m <= m_hi)
            if not sel.any():
                continue'''
new = '''def load_kinematics(m_lo, m_hi, cap=KIN_LOAD_CAP, split="all"):
    keys = ("pt1", "eta1", "phi1", "q1", "pt2", "eta2", "phi2", "q2")
    acc = {k: [] for k in keys}
    tot = 0
    for sh in sorted(DSET.glob("part-*.npz")):
        with np.load(sh) as z:
            m = z["m"]
            sel = (m >= m_lo) & (m <= m_hi)
            if split != "all":
                # event-level split, identical predicate to measure_anchor --split
                eid = z["event_id"]
                sel = sel & (((eid % 2) == 0) == (split == "train"))
            if not sel.any():
                continue'''
assert old in s
s = s.replace(old, new, 1)

# 2. the CLI flag
old2 = '    ap.add_argument("--kin-cap", type=int, default=KIN_LOAD_CAP,'
new2 = ('    ap.add_argument("--split", choices=("all", "train", "test"), default="all",\n'
        '                    help="event-level split, same predicate as measure_anchor --split")\n'
        '    ap.add_argument("--kin-cap", type=int, default=KIN_LOAD_CAP,')
assert old2 in s
s = s.replace(old2, new2, 1)

# 3. thread it through the call
old3 = "kin = load_kinematics(float(edges[0]), float(edges[-1]), args.kin_cap)"
new3 = "kin = load_kinematics(float(edges[0]), float(edges[-1]), args.kin_cap, args.split)"
assert old3 in s
s = s.replace(old3, new3, 1)
p.write_text(s, encoding="utf-8-sig" if bom else "utf-8", newline="\n")
ast.parse(s)
print("validate_hist: --split wired end to end")
for i,l in enumerate(s.splitlines(),1):
    if "split" in l.lower(): print(f"  {i}: {l.strip()[:90]}")
