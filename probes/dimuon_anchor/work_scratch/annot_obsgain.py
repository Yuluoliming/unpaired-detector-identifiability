import json, pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/observable_gain.json")
d = json.loads(p.read_text(encoding="utf-8"))
d["raw_width_version"] = {
 "note": "with the raw opening-angle width per cell (no truth subtraction)",
 "sigma_worst_both": 1.535e-4, "improvement": 1.0,
 "why": ("the per-cell spread of the opening angle (median 29.7 mrad) dwarfs the "
         "smearing contribution (~0.006 mrad), so the raw width carries almost no "
         "sigma_phi information")}
d["residual_version"] = d.pop("sigma_worst", None)
d["reading"] = (
 "TWO versions of the same idea, and they bracket the answer. With the RAW per-cell "
 "opening-angle width the improvement is 1.0x: the kinematic spread across events in "
 "a cell swamps the smearing. With the RESIDUAL against the unsmeared truth of the "
 "same event the improvement is 5.5x, because the residual width is 0.1 mrad instead "
 "of 30 mrad. The 5.5x is an UPPER BOUND: it needs a per-event truth estimate, which "
 "the data do not provide. A practical implementation would model the decay-angle "
 "distribution of a two-body resonance in each (m, pT, y) cell and fit the smearing "
 "to the SHAPE of the opening-angle distribution, whose information lies between "
 "these two numbers.")
d["what_it_would_take"] = (
 "no new data: the muon directions are already in the open release. What is needed is "
 "a forward model of the opening-angle distribution given (m, pT, y) for a two-body "
 "decay, which is analytic up to the acceptance.")
p.write_text(json.dumps(d, indent=1), encoding="utf-8")
print("artifact annotated with the upper-bound caveat")
