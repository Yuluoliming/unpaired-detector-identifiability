# -*- coding: utf-8 -*-
"""The 13 configurations of task HOREV1 (shared by make_reference.py, compare.py and path_dependence.py).

Label: kit for a second implementation; wraps the EXISTING code (read only) to produce the reference in the new output schema.
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = os.path.dirname(HERE)
ROOT = os.path.dirname(PROBES)
PAYLOAD = os.path.join(ROOT, "task_book", "HOREV1_payload")
NI_DIR = os.path.join(PROBES, "2026-12-04_network_interpolation")
GI_DIR = os.path.join(PROBES, "2026-12-09_global_track_rule", "interp")

NET = ["B", "N", "N15", "N25", "Nfz", "Noff", "Nold"]
CHARM_VARIANTS = ["V1p"] + NET + ["N_alt", "N_nopass"]

# id, name, region, data-source (file key, os array, ss array), weight_pt, reference variant, variants, legacy name (in the stored results), legacy file
CONFIGS = [
    ("A1", "Jpsi, rule, SS all", "Jpsi", ("ni", "Jpsi_os", "Jpsi_ss_all"), False, None, CHARM_VARIANTS, "Jpsi|rule, SS all", "ka2"),
    ("A2", "psi2S, rule, SS all", "psi2S", ("ni", "psi2S_os", "psi2S_ss_all"), False, None, CHARM_VARIANTS, "psi2S|rule, SS all", "ka2"),
    ("A3", "Z, all", "Z", ("gi", "Z_os_all", "Z_ss_all"), False, None, NET, "Z|all", "ka2"),
    ("A4", "Ups, all, weighted, reference N", "Ups", ("gi", "Ups_os_all", "Ups_ss_all"), True, "N", NET, "Ups|all|weighted, reference N", "ka2"),
]
for _i, (_dn, _o, _s) in enumerate((("all", "all", "all"), ("glob", "glob", "glob"), ("glob, SS all", "glob", "all")), start=1):
    CONFIGS += [
        ("B%d" % (3 * _i - 2), "Z, %s, N and V1" % _dn, "Z", ("gi", "Z_os_" + _o, "Z_ss_" + _s), False, None, ["N", "V1"], "Z|%s|N, V1" % _dn, "dataonly"),
        ("B%d" % (3 * _i - 1), "Ups, %s, weighted, reference N" % _dn, "Ups", ("gi", "Ups_os_" + _o, "Ups_ss_" + _s), True, "N", ["N"], "Ups|%s|weighted, reference N" % _dn, "dataonly"),
        ("B%d" % (3 * _i), "Ups, %s, weighted, reference V1" % _dn, "Ups", ("gi", "Ups_os_" + _o, "Ups_ss_" + _s), True, "V1", ["V1"], "Ups|%s|weighted, reference V1" % _dn, "dataonly"),
    ]
LEGACY_FILES = {"ka2": os.path.join(GI_DIR, "gi_fit_results_ka2.json"), "dataonly": os.path.join(GI_DIR, "gi_fit_results_dataonly.json")}
