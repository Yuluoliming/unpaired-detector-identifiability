# -*- coding: utf-8 -*-
"""Compare a REV3-f table with SYN_reference.txt.

Usage: python -B compare_synthetic.py <SYN_reference.txt> <my table> [--all]
Default: only the lines that start with the star are judged.  --all also lists the other lines (information only).
Tolerance: rho values absolute 0.001; every other value relative 0.5 percent.
"""
import sys

sys.stdout.reconfigure(encoding="utf-8")

STAR = "★"
LABEL_KEYS = {"k", "sigQ", "G", "pT", "f"}


def isnum(s):
    try:
        float(s)
        return True
    except ValueError:
        return False


def parse(line):
    """-> (label, [(key, value)]) or None."""
    s = line.strip()
    if not s or s.startswith("#") or s.startswith("==="):
        return None
    if "|" in s and "=" not in s:
        left, right = s.split("|", 1)
        lt = left.split()
        rt = right.split()
        if lt and all(isnum(t) for t in lt) and rt and all(isnum(t) for t in rt):
            label = "R7c " + " ".join(format(float(t), "g") for t in lt)
            return label, [("rho{}".format(i), float(t)) for i, t in enumerate(rt)]
        return None
    lab = []
    data = []
    for t in s.split():
        if "=" in t:
            k, v = t.rsplit("=", 1)
            if k and isnum(v) and k not in LABEL_KEYS:
                data.append((k, float(v)))
                continue
        if t in ("|", ";"):
            continue
        lab.append(t)
    if not data:
        return None
    # the two R8a lines of one case share their label; split them by the first data key
    label = " ".join(lab)
    if label.startswith("R8a"):
        label += " [" + data[0][0].split("(")[0] + "]"
    return label, data


def is_rho(label, key):
    if label.startswith("R7c"):
        return True
    if "rho:" in label:
        return True
    return key.startswith("rho")


def main():
    ref_path, my_path = sys.argv[1], sys.argv[2]
    show_all = "--all" in sys.argv
    # labels that repeat (the P1 cell lines, the R8g lines) are told apart by their order of appearance
    mine = {}
    seen_m = {}
    with open(my_path, encoding="utf-8") as fh:
        for line in fh:
            p = parse(line)
            if p:
                seen_m[p[0]] = seen_m.get(p[0], 0) + 1
                mine[(p[0], seen_m[p[0]])] = p[1]
    seen_r = {}
    n_star = n_ok = n_bad = n_missing = n_numbers = 0
    worst_rho = 0.0
    worst_rel = 0.0
    bad_lines = []
    with open(ref_path, encoding="utf-8") as fh:
        for raw in fh:
            star = raw.startswith(STAR)
            body = raw[1:] if star else raw
            p = parse(body)
            if p is None:
                continue
            if not star and not show_all:
                continue
            label, ref = p
            seen_r[label] = seen_r.get(label, 0) + 1
            occ = seen_r[label]
            if star:
                n_star += 1
            if (label, occ) not in mine:
                print("MISSING  " + label)
                if star:
                    n_missing += 1
                    bad_lines.append(label)
                continue
            my = mine[(label, occ)]
            if occ > 1:
                label = label + " #" + str(occ)
            ok = len(my) >= len(ref)
            mx_rho = 0.0
            mx_rel = 0.0
            notes = []
            for i, (k, rv) in enumerate(ref):
                if i >= len(my) or my[i][0] != k:
                    ok = False
                    notes.append("key mismatch at {}".format(k))
                    break
                mv = my[i][1]
                if star:
                    n_numbers += 1
                if is_rho(label, k):
                    d = abs(mv - rv)
                    mx_rho = max(mx_rho, d)
                    if not d <= 0.001 + 1e-9:
                        ok = False
                        notes.append("{}: ref {} mine {}".format(k, rv, mv))
                else:
                    d = abs(mv - rv) / abs(rv) if rv != 0 else (0.0 if abs(mv) < 1e-12 else float("inf"))
                    mx_rel = max(mx_rel, d)
                    if not d <= 0.005 + 1e-9:
                        ok = False
                        notes.append("{}: ref {} mine {}".format(k, rv, mv))
            if star:
                worst_rho = max(worst_rho, mx_rho)
                worst_rel = max(worst_rel, mx_rel)
                if ok:
                    n_ok += 1
                else:
                    n_bad += 1
                    bad_lines.append(label)
            print("{} {} | max abs dev (rho) {:.4f} | max rel dev (other) {:.3%} | {}{}".format(
                "OK  " if ok else "FAIL", "*" if star else " ", mx_rho, mx_rel, label, (" :: " + "; ".join(notes)) if notes else ""))
    print("")
    print("star lines: {}  ok: {}  fail: {}  missing: {}  numbers compared on star lines: {}".format(n_star, n_ok, n_bad, n_missing, n_numbers))
    print("worst abs dev of rho on star lines: {:.4f}; worst rel dev of other values on star lines: {:.3%}".format(worst_rho, worst_rel))
    if bad_lines:
        print("NOT MATCHED: " + " || ".join(bad_lines))
    else:
        print("ALL STAR LINES MATCH")


if __name__ == "__main__":
    main()
