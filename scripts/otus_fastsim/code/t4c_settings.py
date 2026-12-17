"""T4c settings files: single-state onia restriction + phase-space bias.

Source of every setting name and default value: the Pythia 8.318 xml documentation
installed at ~/hep/pythia8/share/Pythia8/xmldoc/ (quoted in docs/T4c_STATUS.md K1).

Reproducing the T4b production model: T4b used Onia:all(3S1) = on with the default
state vectors, so all four 3S1 states were produced by the same 2->2 processes.
Here the same processes are kept, restricted to one state:
  * the master switch Onia:all(3S1) stays on, so the per-process fvec flags (all
    off in the defaults, as in T4b) are switched on by the master switch;
  * the single-production mvec is cut to the target state, and every pvec/fvec of
    that section is cut to the same length (SigmaOnia.cc:150-157 refuses a length
    mismatch);
  * the double-onia mvecs (states(3S1)1 / states(3S1)2, duplicates allowed) are
    filled with the target state so that double production cannot inject the other
    3S1 state either;
  * the other flavour is switched off by emptying its mvecs and every pvec/fvec of
    the corresponding sections (the empty list "{}" is a legal default value, see
    Bottomonium:states(3DJ)).
"""
import os

CH_F = ["gg2ccbar(3S1)[3S1(1)]g", "gg2ccbar(3S1)[3S1(1)]gm", "gg2ccbar(3S1)[3S1(8)]g",
        "qg2ccbar(3S1)[3S1(8)]q", "qqbar2ccbar(3S1)[3S1(8)]g",
        "gg2ccbar(3S1)[1S0(8)]g", "qg2ccbar(3S1)[1S0(8)]q", "qqbar2ccbar(3S1)[1S0(8)]g",
        "gg2ccbar(3S1)[3PJ(8)]g", "qg2ccbar(3S1)[3PJ(8)]q", "qqbar2ccbar(3S1)[3PJ(8)]g"]
BT_F = [f.replace("ccbar", "bbbar") for f in CH_F]
P_NAMES = ["O(3S1)[3S1(1)]", "O(3S1)[3S1(8)]", "O(3S1)[1S0(8)]", "O(3S1)[3P0(8)]"]
DBL_P = ["O(3S1)[3S1(1)]1", "O(3S1)[3S1(1)]2"]
DBL_F = ["gg2doubleccbar(3S1)[3S1(1)]", "qqbar2doubleccbar(3S1)[3S1(1)]"]
DBL_F_BT = [f.replace("ccbar", "bbbar") for f in DBL_F]
# pvec defaults of the kept state, from OniaProcesses.xml
CH_P = ["{1.16}", "{0.0119}", "{0.01}", "{0.01}"]        # 443
PSI2S_P = ["{0.76}", "{0.0050}", "{0.004}", "{0.004}"]   # 100443
BT_P = ["{9.28}", "{0.15}", "{0.02}", "{0.02}"]          # 553
CH_DBL_N, BT_DBL_N = 3, 6                                 # default lengths of the double mvecs
STATE_FLAVOUR = {443: ("ch", CH_P, CH_DBL_N), 100443: ("ch", PSI2S_P, CH_DBL_N),
                 553: ("bt", BT_P, BT_DBL_N)}


def _rep(v, n):
    return "{%s}" % ",".join([str(v)] * n)


def restriction_lines(state, master=True):
    flavour, pvals, ndbl = STATE_FLAVOUR[state]
    keep_ch = flavour == "ch"
    lines = []
    if master:
        lines.append("Onia:all(3S1) = on")
    if keep_ch:
        tgt, tgt_f, tgt_dbl_p, tgt_dbl_f, tgt_n = "Charmonium", CH_F, DBL_P, DBL_F, CH_DBL_N
        off, off_f, off_dbl_p, off_dbl_f = "Bottomonium", BT_F, DBL_P, DBL_F_BT
    else:
        tgt, tgt_f, tgt_dbl_p, tgt_dbl_f, tgt_n = "Bottomonium", BT_F, DBL_P, DBL_F_BT, BT_DBL_N
        off, off_f, off_dbl_p, off_dbl_f = "Charmonium", CH_F, DBL_P, DBL_F
    # kept flavour: single production for one state, double mvecs filled with it
    lines.append("%s:states(3S1) = {%d}" % (tgt, state))
    lines += ["%s:%s = %s" % (tgt, p, v) for p, v in zip(P_NAMES, pvals)]
    lines += ["%s:%s = {off}" % (tgt, f) for f in tgt_f]
    lines.append("%s:states(3S1)1 = %s" % (tgt, _rep(state, tgt_n)))
    lines.append("%s:states(3S1)2 = %s" % (tgt, _rep(state, tgt_n)))
    # removed flavour: every mvec/pvec/fvec of the two 3S1 sections emptied
    lines.append("%s:states(3S1) = {}" % off)
    lines += ["%s:%s = {}" % (off, p) for p in P_NAMES]
    lines += ["%s:%s = {}" % (off, f) for f in off_f]
    lines.append("%s:states(3S1)1 = {}" % off)
    lines.append("%s:states(3S1)2 = {}" % off)
    lines += ["%s:%s = {}" % (off, p) for p in off_dbl_p]
    lines += ["%s:%s = {}" % (off, f) for f in off_dbl_f]
    return lines


def bias_lines(pow_, ref):
    if pow_ and pow_ > 0:
        return ["PhaseSpace:bias2Selection = on",
                "PhaseSpace:bias2SelectionPow = %g" % float(pow_),
                "PhaseSpace:bias2SelectionRef = %g" % float(ref)]
    return ["PhaseSpace:bias2Selection = off"]


def write_settings(path, state, pow_, ref):
    lines = ["# T4c settings: single-state onia restriction (state %d) and phase-space bias." % state,
             "# All setting names and vector defaults from Pythia 8.318 xmldoc",
             "# (~/hep/pythia8/share/Pythia8/xmldoc/OniaProcesses.xml, PhaseSpaceCuts.xml).",
             "# Written by code/t4c_settings.py; do not edit by hand."]
    lines += restriction_lines(state)
    lines += bias_lines(pow_, ref)
    with open(path, "w", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
    return path


if __name__ == "__main__":
    import sys
    write_settings(sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]))
