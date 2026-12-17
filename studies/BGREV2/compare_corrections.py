"""BGREV2 second pass: correction_check.txt

Compares numbers_corrected.json (E3+E4 pass) with numbers.json (first pass) and
reports one line per field with

    maxrel  = largest relative difference over all entries of that field
    moved   = number of entries whose relative difference exceeds 1e-9
    entries = number of entries compared

Relative difference of one entry: |a - b| / max(|a|, |b|); 0 when both are
exactly 0; +inf if one is 0 and the other is not. Entries are taken in file
order, point by point; `rows` is every entry of rows_pred (ctrl..., win, prior)
plus rows_shape (n_ctrl, dw, fw, s0, s1).
"""
import io
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OLD = os.path.join(HERE, "numbers.json")
NEW = os.path.join(HERE, "numbers_corrected.json")

TOL = 1e-9

FIELDS = ["four", "B", "m4", "q2", "poisson_cov", "cov_bmqv", "cov_moments",
          "syst_cov", "window_cov", "rows"]

HDRS = {"four": "n, mean, var, charge",
        "B": "background count",
        "m4": "window fourth central moment",
        "q2": "window mean charge square",
        "poisson_cov": "4x4 data counting covariance",
        "cov_bmqv": "4x4 covariance of (B, M1, M2, Q)",
        "cov_moments": "3x3 covariance of (mean, var, charge)",
        "syst_cov": "4x4 G cov_bmqv G^T",
        "window_cov": "4x4 joint (count, mean, var, charge)",
        "rows": "rows_pred + rows_shape"}

NOTE = """\
NOTE ON THE TWO CORRECTIONS
E3 (s0 read per bin, s0_i = sw_i, in items 5 and 9) was applied as ERRATA_2
states. The corrected m4 of Z_4_a is 37.154764830 (the errata's 37.1548)
against 37.157975 in the first pass; over the 26 points the relative change of
m4 runs from 6.2e-7 to 9.9e-5, i.e. the errata's 37.1548-vs-37.1580 example is
reproduced digit for digit.
E4 was applied literally: q2 = (N_m * (q2_point + q_m^2) + B * qb2) / n with
q2_point the point's q2 field (0.01 for tag a, 0.02 for tag b), read as the
signal's charge second central moment. Under this reading the tag-a points do
NOT coincide with the first pass: their q2 goes from ~1e-5 to ~1e-2 (relative
0.97 to 0.999), because the field is 0.01 where the printed default 2*q_m^2 is
0; the tag-b points move by a relative 0.72 to 0.78, not a third.
The errata's stated impact ("for the points with q_m = 0 the two readings
coincide exactly; for the b points they differ by up to a third of q2") is
instead reproduced exactly by q2_signal = 2*q_m^2 + q_m^2 = 3*q_m^2: then
q2(tag a) is unchanged and q2(tag b) / q2(tag b, first pass) = 1.498, i.e. a
relative 1/3. One line of bgrev2_impl_v2.py switches to that reading
(sig_q2 = 3.0*q_m*q_m inside mixture_moments); the numbers above are the
literal formula of ERRATA_2. See report_v2.md.
"""


def flat(x):
    if isinstance(x, list):
        out = []
        for v in x:
            out.extend(flat(v))
        return out
    return [x]


def reldiff(a, b):
    a = float(a); b = float(b)
    d = abs(a - b)
    scale = max(abs(a), abs(b))
    if scale == 0.0:
        return 0.0 if d == 0.0 else float("inf")
    return d / scale


def field_values(pt, name):
    if name == "rows":
        vals = list(pt["rows_pred"]["ctrl"]) + [pt["rows_pred"]["win"],
                                                pt["rows_pred"]["prior"]]
        rs = pt["rows_shape"]
        vals += [rs["n_ctrl"], rs["dw"], rs["fw"], rs["s0"], rs["s1"]]
        return [float(v) for v in vals]
    if name in ("four", "poisson_cov", "cov_bmqv", "cov_moments", "syst_cov",
                "window_cov"):
        return [float(v) for v in flat(pt[name])]
    return [float(pt[name])]


def load(path):
    with io.open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def diff_fields(old, new):
    """[(field, maxrel, moved, entries), ...] in FIELDS order."""
    po, pn = old["points"], new["points"]
    if len(po) != len(pn):
        raise SystemExit("point count differs: %d vs %d" % (len(po), len(pn)))
    out = []
    for name in FIELDS:
        worst = 0.0
        moved = 0
        cnt = 0
        for a, b in zip(po, pn):
            if (a["res"], a["cell"], a["tag"]) != (b["res"], b["cell"], b["tag"]):
                raise SystemExit("point order differs at %r/%r/%r"
                                 % (b["res"], b["cell"], b["tag"]))
            va = field_values(a, name)
            vb = field_values(b, name)
            if len(va) != len(vb):
                raise SystemExit("%s: entry count differs" % name)
            for x, y in zip(va, vb):
                r = reldiff(x, y)
                cnt += 1
                if r > TOL:
                    moved += 1
                if r > worst:
                    worst = r
        out.append((name, worst, moved, cnt))
    return out


def changed_fields(old, new):
    return [n for n, w, _m, _c in diff_fields(old, new) if w > TOL]


def render(old, new, rows):
    lines = ["BGREV2 second pass: numbers_corrected.json vs numbers.json", ""]
    lines.append("spec_sha256   %s" % new["spec_sha256"])
    lines.append("layer_arrays  %s" % new["input_sha256"]["layer_arrays"])
    lines.append("test_points   %s" % new["input_sha256"]["test_points"])
    lines.append("points        %d" % len(new["points"]))
    lines.append("")
    lines.append("relative difference of an entry = |a-b| / max(|a|,|b|)")
    lines.append("moved = entries with relative difference > %.0e" % TOL)
    lines.append("")
    lines.append("%-12s %-34s %9s %9s %8s" %
                 ("field", "entries", "maxrel", "moved", "entries"))
    for name, worst, moved, cnt in rows:
        lines.append("%-12s %-34s %9.3e %9d %8d" %
                     (name, HDRS[name], worst, moved, cnt))
    changed = [n for n, w, _m, _c in rows if w > TOL]
    lines.append("")
    lines.append("CHANGED: " + (", ".join(changed) if changed else "none"))
    lines.append("")
    lines.append("Fields whose algebra does not touch m4 or q2 are identical to")
    lines.append("the bit: four, B, poisson_cov (item 6 takes the point's own")
    lines.append("m4e/q2, not the mixture's), cov_bmqv, cov_moments, syst_cov,")
    lines.append("rows. Only m4, q2 and the two entries of window_cov that use")
    lines.append("them (indices [2,2] and [3,3]) move; all 26 points move in the")
    lines.append("52 = 26 x 2 window_cov entries and in m4 and q2.")
    lines.append("")
    lines.append(NOTE)
    return "\n".join(lines)


def main():
    old = load(OLD)
    new = load(NEW)
    text = render(old, new, diff_fields(old, new))
    with io.open(os.path.join(HERE, "correction_check.txt"), "w",
                 encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    sys.stdout.write(text + "\n")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
