# -*- coding: utf-8 -*-
"""Helpers of the Gauss-Newton iteration of the expansion point (probe; CPU; no fit library is imported).

  python -B tp_gn.py ref <fit name> <k>     write theta_ref<k>.json = the FULL theta of kbase4_<fit name>.json
  python -B tp_gn.py closed <fit name>      exit code 0 when tp_closure_<fit name>.json is self-consistent: every
                                            mean and variance entry of "J" and "Z" (the closure as it is) within
                                            0.3 data errors (the rule in kbase4.py's docstring); 1 otherwise
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
LINE = 0.3


def main():
    what, name = sys.argv[1], sys.argv[2]
    if what == "ref":
        k = int(sys.argv[3])
        b = json.load(open(os.path.join(HERE, "kbase4_%s.json" % name), encoding="utf-8"))
        json.dump({"theta_ref": b["theta"], "source": "kbase4_%s.json: the full theta (c and s included)" % name, "names": b["names"],
                   "previous_theta_ref": b["theta_ref"]}, open(os.path.join(HERE, "theta_ref%d.json" % k), "w", encoding="utf-8"), indent=1)
        print("theta_ref%d.json written from %s" % (k, name))
        return 0
    c = json.load(open(os.path.join(HERE, "tp_closure_%s.json" % name), encoding="utf-8"))
    worst = max(c["largest_in_data_errors"]["%s %s" % (t, q)][0] for t in ("J", "Z") for q in ("mean", "var"))
    print("closure of %s as it is: largest mean or variance entry %.3f data errors (line %.1f)" % (name, worst, LINE))
    return 0 if worst <= LINE else 1


if __name__ == "__main__":
    sys.exit(main())
