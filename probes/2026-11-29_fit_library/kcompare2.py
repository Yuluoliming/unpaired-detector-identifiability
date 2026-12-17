# -*- coding: utf-8 -*-
"""The model's window moments against the layer's fitted signal moments (raw data moments include the background)."""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.stdout.reconfigure(encoding="utf-8")
KB = json.load(open(os.path.join(HERE, "kbackend_theta0.json"), encoding="utf-8"))["cells"]
FD = json.load(open(os.path.join(ROOT, "probes", "2026-11-29_background_layer", "bg_fitlayer.json"), encoding="utf-8"))
VD = json.load(open(os.path.join(HERE, "kbackend_vs_data.json"), encoding="utf-8"))
out = {}
print("%-5s %10s %10s %10s %10s %10s %10s %8s" % ("cell", "model_mean", "signal_mean", "raw_mean", "model_var", "signal_var", "raw_var", "n"))
for res in ("Z", "J"):
    out[res] = {}
    mom = KB[res]["moments"]
    for cell in sorted(mom, key=lambda s: int(s)):
        k = mom[cell]
        mm, vm = k["mean"], k["var"]
        fit = FD[res][cell]["fit"]
        vm_sig, tm = fit["v_m"], fit["m_m"]
        raw = VD[res + "_" + cell]
        rmean, rvar = raw["data"][1], raw["data"][2]
        out[res][cell] = {"model_mean": mm, "model_var": vm, "signal_mean": tm, "signal_var": vm_sig,
                          "raw_mean": rmean, "raw_var": rvar, "fw": k.get("fw"), "n": k.get("n")}
        print("%-5s %10.4f %10.4f %10.4f %10.5f %10.5f %10.5f %8s" % (res + cell, mm, tm, rmean, vm, vm_sig, rvar, str(k.get("n"))))
json.dump(out, open(os.path.join(HERE, "kbackend_vs_signal.json"), "w", encoding="utf-8"), indent=1)
print("wrote kbackend_vs_signal.json")
