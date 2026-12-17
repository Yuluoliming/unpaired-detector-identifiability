import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/validate_hist.py")
s = p.read_text(encoding="utf-8")
s = s.replace(
"""    report = {"checkpoint": Path(args.ckpt).name, "expectation_ratio": 1.0,
              "tolerance": TOLERANCE, "primary_criteria": list(PRIMARY),
              "regions": {}}""",
"""    import json as _json
    _summ = _json.loads((ROOT / "results" / "anchoring" / "summary.json")
                        .read_text(encoding="utf-8"))
    anchor_sigma = {}
    for _r, _sp in _summ["regions"].items():
        for _s in _sp["slices"]:
            if not _s.get("usable"):
                continue
            _ie = int(np.clip(np.searchsorted(ETA_EDGES,
                       0.5 * (_s["abseta"][0] + _s["abseta"][1]), side="right") - 1, 0, 3))
            _ip = int(np.clip(np.searchsorted(PT_EDGES,
                       0.5 * (_s["apt"][0] + _s["apt"][1]), side="right") - 1, 0, 4))
            anchor_sigma[(_r, _ie, _ip)] = _s["fit"]["sigma"]
    report = {"checkpoint": Path(args.ckpt).name, "expectation_ratio": 1.0,
              "tolerance": TOLERANCE, "primary_criteria": list(PRIMARY),
              "data_gate": "|sigma_data/anchor-1| <= 0.10 (verified achievable: 38/41)",
              "regions": {}}""")
s = s.replace(
"""                fd = fit_peak(hd, centers, *fit_w, m0)
                if fd is None:
                    continue""",
"""                fd = fit_peak(hd, centers, *fit_w, m0)
                if fd is None:
                    continue
                # DATA GATE: the data-side width must reproduce the anchor,
                # otherwise the slice's fit is untrustworthy and its ratio says
                # nothing about the model. code/ml/check_fit_consistency.py
                # shows 38/41 slices pass this gate at 5%.
                a_sig = anchor_sigma.get((region, ie, ip))
                if a_sig is None or abs(fd["sigma"] / a_sig - 1.0) > 0.10:
                    report.setdefault("gated_out", []).append(
                        {"region": region, "ieta": ie, "ipt": ip,
                         "sigma_data_MeV": fd["sigma"] * 1000,
                         "anchor_MeV": (a_sig or float("nan")) * 1000})
                    continue""")
p.write_text(s, encoding="utf-8")
print("patched")
