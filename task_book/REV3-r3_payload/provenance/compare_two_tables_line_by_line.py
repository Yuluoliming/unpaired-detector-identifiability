"""Line-by-line comparison of two tables written in the SYN_reference layout.
usage: cmp_tables.py <reference> <candidate> [--stars-only]
A number is compared absolutely (0.001) when it is a rho, relatively (0.5 %) otherwise.
"""
import io, re, sys
sys.stdout.reconfigure(encoding="utf-8")
ref_path, cand_path = sys.argv[1], sys.argv[2]
stars_only = "--stars-only" in sys.argv
NUM = r"-?\d+\.?\d*(?:[eE][-+]?\d+)?"
IDKEYS = ("k", "sigQ", "G", "pT", "f", "class", "cell", "eig#", "x")
FLOOR = re.compile(r"^(%s) (%s) \|" % (NUM, NUM))


def read(p):
    raw = open(p, "rb").read()
    for enc in ("utf-8-sig", "utf-16"):
        try:
            return raw.decode(enc).splitlines()
        except Exception:
            pass
    raise SystemExit("cannot decode " + p)


def parse(lines):
    out = {}
    section = ""
    for raw in lines:
        star = raw.lstrip().startswith("★")
        l = " ".join(raw.replace("★", " ").split())
        if not l or l.startswith("#"):
            continue
        if l.startswith("==="):
            section = l
            continue
        if not (l.startswith("R7") or l.startswith("R8") or FLOOR.match(l) or l.startswith("rho_i sorted") or l.startswith("cell ") or re.match(r"^[a-z]+_g\d FSH1=", l) or l.startswith("v =")):
            continue
        ids = []
        for m in re.finditer(r"([A-Za-z_#]+)=(%s)(?=[ ,]|$)" % NUM, l):
            if m.group(1) in IDKEYS:
                ids.append(m.group(1) + "=" + m.group(2))
        fm = FLOOR.match(l)
        if fm:
            ids = ["floor", fm.group(1), fm.group(2)]
        m = re.match(r"^cell (\d+)", l)
        if m:
            ids = ["cell", m.group(1)]
        shape = re.sub(NUM, "#", l)
        key = (section if (fm or l.startswith("rho_i") or l.startswith("cell ") or l.startswith("v =") or "FSH1=" in l) else "", shape, tuple(ids))
        n = 0
        while (key, n) in out:
            n += 1
        nums = []
        for m in re.finditer(NUM, l):
            pre = l[:m.start()]
            word = re.findall(r"[A-Za-z_()|\-]+", pre[-22:])
            nums.append((word[-1] if word else "", float(m.group(0)), pre))
        out[(key, n)] = (l, nums, star)
    return out


R, C = parse(read(ref_path)), parse(read(cand_path))
missing = [k for k in R if k not in C and (R[k][2] or not stars_only)]
extra = [k for k in C if k not in R]
n_lines = n_nums = n_bad = 0
worst_rho = worst_rel = 0.0
for k, (l, nums, star) in R.items():
    if stars_only and not star:
        continue
    if k not in C:
        continue
    l2, nums2, _ = C[k]
    n_lines += 1
    if len(nums) != len(nums2):
        print("COUNT MISMATCH\n  ref : %s\n  cand: %s" % (l[:200], l2[:200]))
        n_bad += 1
        continue
    is_rho_line = (" rho:" in l) or bool(FLOOR.match(l)) or l.startswith("rho_i sorted") or "rho_i(Z) sorted" in l
    bad_here = []
    for (w, a, pre), (_, b, _) in zip(nums, nums2):
        n_nums += 1
        rho_like = is_rho_line or "rho" in w or "drho" in pre[-12:] or "FSH" in w
        if rho_like:
            d = abs(a - b)
            worst_rho = max(worst_rho, d)
            if d > 0.001 + 1e-9:
                bad_here.append((w, a, b))
        else:
            d = abs(a - b) / max(abs(a), 1e-300) if a != b else 0.0
            if abs(a) < 1e-12 and abs(b) < 1e-12:
                d = 0.0
            # numbers printed to few digits: allow half a unit in the last printed place
            if d > 0.005:
                bad_here.append((w, a, b))
            else:
                worst_rel = max(worst_rel, d)
    if bad_here:
        n_bad += 1
        print("DIFF  %s" % l[:150])
        for w, a, b in bad_here:
            print("        %s ref=%g cand=%g" % (w, a, b))
print("lines compared %d, numbers compared %d, lines with a difference %d" % (n_lines, n_nums, n_bad))
print("worst rho difference %.5f ; worst relative difference among passing others %.4f" % (worst_rho, worst_rel))
print("reference lines with no counterpart: %d ; candidate lines with no counterpart: %d" % (len(missing), len(extra)))
for k in missing[:15]:
    print("  missing:", R[k][0][:140])
for k in extra[:15]:
    print("  extra  :", C[k][0][:140])
